"""
Pipeline:
  1. Load config
  2. Clean entities (lingua-detector → English only)
  3. Generate / load personas (CAMEL PersonaHub)
  4. Distributed generation (multi-agent structured loop + phoneme + TTS)
  5. Write final JSONL dataset(s) with Pydantic-validated records

"""

import argparse

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speech_data_gen.config.config_loader import load_config
from speech_data_gen.data_gen.entity_cleaner import clean_entities
from speech_data_gen.data_gen.model_factory import create_generator_model
from speech_data_gen.data_gen.persona_hub_loader import get_or_create_personas
from speech_data_gen.data_gen.distributed import init_ray, run_distributed_pipeline, run_sequential_pipeline
from speech_data_gen.data_gen.utils import write_jsonl, read_jsonl, generate_run_id, split_results_by_language

from speech_data_gen.logger import get_logger
logger = get_logger(__name__, "main.log")




def parse_args():
    parser = argparse.ArgumentParser(description="Synthetic multilingual NER dataset generator")
    parser.add_argument("--config", "-c", default="config/config.yaml")
    parser.add_argument("--skip-cleaning", action="store_true")
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--max-entities", type=int, default=None)
    parser.add_argument("--max-personas", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    run_id = generate_run_id()
    logger.info("=" * 70)
    logger.info("Pipeline run: %s", run_id)
    logger.info("=" * 70)

    # ── Step 1: Clean entities ──
    if args.skip_cleaning and Path(config.paths["cleaned_entities"]).exists():
        logger.info("Skipping entity cleaning — loading existing.")
        entities = read_jsonl(config.paths["cleaned_entities"])
    else:
        logger.info("Step 1: Cleaning entities …")
        entities = clean_entities(config)

    if args.max_entities:
        entities = random.sample(entities, args.max_entities)

    logger.info("Entities: %d", len(entities))

    # ── Step 2: Personas ──
    logger.info("Step 2: Generating personas via PersonaHub …")
    generator_model = create_generator_model(config)
    personas = get_or_create_personas(generator_model, config)

    if args.max_personas:
        personas = personas[:args.max_personas]

    logger.info("Personas: %d", len(personas))
    for p in personas:
        logger.info("  • %s — %s", p.name, p.description[:80])

    # ── Step 3: Generation pipeline ──
    logger.info("Step 3: Running generation pipeline …")
    logger.info("  Target languages: %s", config.languages['targets'])
    logger.info("  Entity types: %s", config.entity_types['allowed'])

    use_ray = config.ray_cfg.get("enabled", True) and not args.sequential

    if use_ray:
        ray_ok = init_ray(config)
        if ray_ok:
            results = run_distributed_pipeline(entities, personas, config)
        else:
            results = run_sequential_pipeline(entities, personas, config)
    else:
        results = run_sequential_pipeline(entities, personas, config)

    # ── Step 4: Write output ──
    logger.info("Step 4: Writing output datasets …")

    write_jsonl(results, config.paths["output_dataset"])

    by_lang = split_results_by_language(results)
    output_dir = Path(config.paths["output_dir"])
    for lang, lang_results in by_lang.items():
        lang_path = output_dir / f"{lang}_en_dataset_{run_id}.jsonl"
        write_jsonl(lang_results, str(lang_path))

    # ── Summary ──
    logger.info("=" * 70)
    logger.info("Pipeline complete!")
    logger.info("  Run ID       : %s", run_id)
    logger.info("  Total samples : %d", len(results))
    logger.info("  Output        : %s", config.paths["output_dataset"])
    for lang, lr in by_lang.items():
        logger.info("    %s : %d samples", lang, len(lr))
    logger.info("=" * 70)


if __name__ == "__main__":
    main()