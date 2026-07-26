"""
Distributed execution layer using Ray.
WorkerActor keeps vLLM-backed CAMEL models loaded across tasks.
"""

import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import ray
from tqdm import tqdm

from speech_data_gen.config.config_loader import Config
from speech_data_gen.data_gen.audio_generator import AudioGenerator
from speech_data_gen.data_gen.model_factory import create_models
from speech_data_gen.data_gen.persona_hub_loader import Persona
from speech_data_gen.data_gen.worker import process_single_sample
from speech_data_gen.logger import get_logger

logger = get_logger(__name__, "distributed.log")


def init_ray(config: Config) -> bool:

    ray_cfg = config.ray_cfg
    if not ray_cfg.get("enabled", True):
        logger.info("Ray disabled — running single-process.")
        return False
    ray.init(ignore_reinit_error=True, num_cpus=ray_cfg.get("num_cpus", 4))
    logger.info("Ray initialised — resources: %s", ray.cluster_resources())
    return True


def _create_worker_actor_class():

    @ray.remote(num_cpus=1)
    class WorkerActor:
        def __init__(self, config_dict: dict):

            self.config = Config(config_dict)
            self.generator_model, self.judge_model = create_models(self.config)
            self.audio_gen = AudioGenerator(
                config=config_dict,
                output_dir=config_dict.get("paths", {}).get("audio_dir"),
            )
            logger.info("WorkerActor initialised.")

        def process(
            self,
            entity: str,
            entity_type: str,
            persona_dict: dict,
            target_language: str,
            sample_counter: int,
            source_file: str,
        ) -> Optional[str]:

            persona = Persona.from_dict(persona_dict)
            return process_single_sample(
                entity=entity,
                entity_type=entity_type,
                persona=persona,
                target_language=target_language,
                config=self.config,
                generator_model=self.generator_model,
                judge_model=self.judge_model,
                audio_gen=self.audio_gen,
                sample_counter=sample_counter,
                source_file=source_file,
            )

    return WorkerActor


def run_distributed_pipeline(
    entities: List[Dict[str, Any]],
    personas: List[Persona],
    config: Config,
) -> List[str]:

    ray_cfg = config.ray_cfg
    num_workers = ray_cfg.get("num_workers", 4)
    max_concurrent = ray_cfg.get("max_concurrent_tasks", 20)
    target_languages = config.languages["targets"]

    # Get entity_type to seed_role mapping from config
    entity_type_mapping = config.personas_cfg.get("entity_type_mapping", {})

    # Group personas by their seed_role for quick lookup
    personas_by_seed_role: Dict[str, List[Persona]] = {}
    for p in personas:
        seed_role = p.seed_role if p.seed_role else p.role
        if seed_role not in personas_by_seed_role:
            personas_by_seed_role[seed_role] = []
        personas_by_seed_role[seed_role].append(p)

    logger.info("Personas grouped by seed_role: %s", list(personas_by_seed_role.keys()))

    WorkerActor = _create_worker_actor_class()
    actors = [WorkerActor.remote(config.raw) for _ in range(num_workers)]
    logger.info("Created %d WorkerActors", num_workers)

    ledger_path = config.paths.get(
        "generated_registry", "data/generated/generated_entities.csv"
    )
    if Path(ledger_path).exists():
        df = pd.read_csv(ledger_path, dtype=str, keep_default_na=False)
        pair_set = set(zip(df["named_entity"], df["language_1"]))
        logger.info(
            "Loaded %d already-generated (entity, lang) pairs from %s",
            len(pair_set),
            ledger_path,
        )
    else:
        pair_set = set()
        logger.info(
            "No generation ledger at %s — generating all entities.", ledger_path
        )

    tasks_spec = []
    counter = 0
    skipped = 0
    for item in entities:
        entity = item["entity"]
        entity_type = item["entity_type"]

        seed_role = entity_type_mapping.get(entity_type, "travel vlogger")  # default
        matching_personas = personas_by_seed_role.get(seed_role, personas)

        persona = random.choice(matching_personas)

        logger.debug(
            "Entity '%s' (type: %s) -> persona '%s' (seed_role: %s)",
            entity,
            entity_type,
            persona.name,
            seed_role,
        )

        for lang in target_languages:
            # Skip if text was already generated for this entity in this language.
            if (entity.lower(), lang) in pair_set:
                skipped += 1
                continue
            counter += 1
            # Use a single file per language
            source_file = f"{lang}_en_dataset.jsonl"
            tasks_spec.append(
                (
                    item["entity"],
                    item["entity_type"],
                    persona.to_dict(),
                    lang,
                    counter,
                    source_file,
                )
            )

    logger.info("Skipped %d (entity, lang) pairs already in ledger", skipped)

    logger.info("Total tasks: %d", len(tasks_spec))

    sample_ids: List[str] = []
    pending = []
    actor_idx = 0

    with tqdm(total=len(tasks_spec), desc="Distributed processing") as pbar:
        for spec in tasks_spec:
            actor = actors[actor_idx % num_workers]
            pending.append(actor.process.remote(*spec))
            actor_idx += 1

            # Drain until in-flight count is back under max_concurrent.
            while len(pending) >= max_concurrent:
                done, pending = ray.wait(pending, num_returns=1)
                for r in ray.get(done):
                    if r is not None:
                        sample_ids.append(r)
                pbar.update(1)

        # Collect remaining in-flight tasks.
        while pending:
            done, pending = ray.wait(pending, num_returns=1)
            for r in ray.get(done):
                if r is not None:
                    sample_ids.append(r)
            pbar.update(1)

    logger.info("Distributed pipeline complete — %d samples.", len(sample_ids))
    return sample_ids


def run_sequential_pipeline(
    entities: List[Dict[str, Any]],
    personas: List[Persona],
    config: Config,
) -> List[str]:

    generator_model, judge_model = create_models(config)
    audio_gen = AudioGenerator(
        config=config.raw,
        output_dir=config.paths.get("audio_dir"),
    )
    target_languages = config.languages["targets"]

    sample_ids: List[str] = []
    counter = 0
    total = len(entities) * len(personas) * len(target_languages)

    with tqdm(total=total, desc="Sequential processing") as pbar:
        for item in entities:
            for persona in personas:
                for lang in target_languages:
                    counter += 1
                    source_file = f"{lang}_en_english_entities_{len(entities)}.jsonl"
                    try:
                        result = process_single_sample(
                            entity=item["entity"],
                            entity_type=item["entity_type"],
                            persona=persona,
                            target_language=lang,
                            config=config,
                            generator_model=generator_model,
                            judge_model=judge_model,
                            audio_gen=audio_gen,
                            sample_counter=counter,
                            source_file=source_file,
                        )
                        if result:
                            sample_ids.append(result)
                    except Exception as exc:
                        logger.error("Failed: %s/%s: %s", item["entity"], lang, exc)
                    pbar.update(1)

    logger.info("Sequential pipeline complete — %d samples.", len(sample_ids))
    return sample_ids
