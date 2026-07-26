"""
Worker module — processes a single (entity, persona, language) tuple.
"""

import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from speech_data_gen.config.config_loader import Config
from speech_data_gen.data_gen.audio_generator import AudioGenerator
from speech_data_gen.data_gen.language_pair import LanguagePair
from speech_data_gen.data_gen.multi_agents import run_multi_agent_loop
from speech_data_gen.data_gen.persona_hub_loader import Persona
from speech_data_gen.data_gen.phoneme_generator import generate_phoneme
from speech_data_gen.data_gen.text_sample import TextSample
from speech_data_gen.logger import get_logger
from speech_data_gen.schema.schemas import (
    ConversationStep,
    IntermediateResults,
    SampleMetadata,
)

logger = get_logger(__name__, "worker.log")


class VoiceCloneContext:
    """Holds resolved voice cloning assets for a given language."""

    def __init__(
        self,
        enabled: bool,
        ref_audio_path: Optional[str],
        ref_text: Optional[str],
        task_type: Optional[str],
    ):
        self.enabled = enabled
        self.ref_audio_path = ref_audio_path
        self.ref_text = ref_text
        self.task_type = task_type


def _load_ref_text_config(ref_text_yaml_path: str) -> List[Dict[str, str]]:
    """Load voice_clone entries from ref_text.yaml."""
    path = Path(ref_text_yaml_path)
    if not path.exists():
        logger.warning("Reference text YAML not found: %s", ref_text_yaml_path)
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data.get("voice_clone", [])
    except Exception as exc:
        logger.error("Error loading reference text YAML: %s", exc)
        return []


def _resolve_voice_clone(
    config: Config,
    target_language: str,
) -> VoiceCloneContext:
    """
    Resolve voice cloning assets for a target language.

    Reads paths from config.yaml:
      - dataset.voice_clone_samples  → base directory with per-language subdirs
      - dataset.ref_text_samples     → YAML file mapping audio filename → transcript
      - voice_cloning.enabled        → master switch
      - tts_server.task_type         → task type to use (typically "Base" for cloning)

    """
    vc_cfg = config.raw.get("voice_cloning", {})
    dataset_cfg = config.raw.get("dataset", {})
    tts_cfg = config.tts_server

    if not vc_cfg.get("enabled", False):
        return VoiceCloneContext(
            enabled=False, ref_audio_path=None, ref_text=None, task_type=None
        )

    voice_clone_samples_dir = dataset_cfg.get(
        "voice_clone_samples", "voice_clone_samples"
    )
    ref_text_yaml_path = dataset_cfg.get("ref_text_samples", "ref_text.yaml")

    # Per-language subdirectory
    voice_clone_dir = Path(voice_clone_samples_dir) / target_language

    # Find reference audio files
    reference_audio_files: List[Path] = []
    if voice_clone_dir.exists():
        reference_audio_files = (
            list(voice_clone_dir.glob("*.wav"))
            + list(voice_clone_dir.glob("*.mp3"))
            + list(voice_clone_dir.glob("*.flac"))
        )

    if not reference_audio_files:
        logger.warning(
            "No reference audio files found in %s for language '%s'",
            voice_clone_dir,
            target_language,
        )
        return VoiceCloneContext(
            enabled=False, ref_audio_path=None, ref_text=None, task_type=None
        )

    # Load reference text mappings
    voice_clones = _load_ref_text_config(ref_text_yaml_path)

    # Randomly select a reference audio file
    ref_audio_file = random.choice(reference_audio_files)
    ref_audio_path = str(ref_audio_file)

    ref_text = None
    for vc_entry in voice_clones:
        if vc_entry.get("id") == ref_audio_file.name:
            ref_text = vc_entry.get("text")
            break

    if not ref_text:
        logger.warning(
            "No reference text found for '%s' — voice cloning will proceed "
            "without ref_text",
            ref_audio_file.name,
        )

    task_type = tts_cfg.get("task_type", "Base")

    return VoiceCloneContext(
        enabled=True,
        ref_audio_path=ref_audio_path,
        ref_text=ref_text,
        task_type=task_type,
    )


def _generate_audio_with_cloning(
    audio_gen: AudioGenerator,
    text_sample: TextSample,
    language_pair: LanguagePair,
    entity_type: str,
    config: Config,
    target_language: str,
    phoneme=Optional[str],
    generate_full_text: bool = True,
    generate_named_entity: bool = True,
) -> Dict[str, Optional[str]]:
    """
    Generate audio for a text sample, using voice cloning if configured.
    Falls back to normal TTS if cloning assets are unavailable.

    ``generate_full_text`` / ``generate_named_entity`` control which pieces are
    synthesized, so callers can regenerate only a missing field.
    """
    vc_cfg = config.raw.get("voice_cloning", {})
    tts_cfg = config.tts_server
    fallback = vc_cfg.get("fallback_to_normal", True)

    # Resolve voice cloning context
    vc = _resolve_voice_clone(config, target_language)

    if vc.enabled and vc.ref_audio_path:
        logger.info(
            "Generating audio with voice cloning — ref: %s, has_ref_text: %s",
            Path(vc.ref_audio_path).name,
            bool(vc.ref_text),
        )
        instruction = tts_cfg.get("instructions")
        if vc.ref_text:
            if phoneme:
                instruction = instruction.format(
                    entity=text_sample.named_entity, phoneme=phoneme
                )
                # logger.debug("instruction:",instruction)
            # Full voice cloning with reference audio + transcript
            audio_results = audio_gen.generate_audio_for_text_sample(
                sample=text_sample,
                language_pair=language_pair,
                category=entity_type,
                reference_audio=vc.ref_audio_path,
                ref_text=vc.ref_text,
                task_type=vc.task_type,
                max_new_tokens=tts_cfg.get("max_new_tokens", 4096),
                instructions=instruction,
                x_vector_only=tts_cfg.get("x_vector_only", False),
                generate_full_text=generate_full_text,
                generate_named_entity=generate_named_entity,
            )
        else:
            # Voice cloning with reference audio only (no transcript)
            audio_results = audio_gen.generate_audio_for_text_sample(
                sample=text_sample,
                language_pair=language_pair,
                category=entity_type,
                reference_audio=vc.ref_audio_path,
                task_type=vc.task_type,
                max_new_tokens=tts_cfg.get("max_new_tokens"),
                instructions=tts_cfg.get("instructions"),
                x_vector_only=tts_cfg.get("x_vector_only", False),
                generate_full_text=generate_full_text,
                generate_named_entity=generate_named_entity,
            )
    else:
        if vc_cfg.get("enabled", False) and not vc.enabled:
            logger.info(
                "Voice cloning enabled but assets unavailable for '%s' — %s",
                target_language,
                "falling back to normal TTS" if fallback else "skipping",
            )
            if not fallback:
                return {"full_text_audio": None, "named_entity_audio": None}

        # Normal TTS without voice cloning
        audio_results = audio_gen.generate_audio_for_text_sample(
            sample=text_sample,
            language_pair=language_pair,
            category=entity_type,
            task_type=tts_cfg.get("task_type"),
            max_new_tokens=tts_cfg.get("max_new_tokens"),
            instructions=tts_cfg.get("instructions"),
            generate_full_text=generate_full_text,
            generate_named_entity=generate_named_entity,
        )

    return audio_results


def _make_sample_id(language: str, entity_type: str, counter: int) -> str:
    return f"{language}_en_{entity_type}_{counter:04d}"


def process_single_sample(
    entity: str,
    entity_type: str,
    persona: Persona,
    target_language: str,
    config: Config,
    generator_model: Any,
    judge_model: Any,
    audio_gen: AudioGenerator,
    sample_counter: int = 1,
    source_file: str = "",
) -> Optional[str]:
    """End-to-end processing of one sample."""
    sample_id = _make_sample_id(target_language, entity_type, sample_counter)

    min_score = config.pipeline.get("min_acceptable_score", 6)

    try:
        text, gen_out, judge_out, refine_out, history = run_multi_agent_loop(
            entity=entity,
            entity_type=entity_type,
            persona=persona,
            target_language=target_language,
            generator_model=generator_model,
            judge_model=judge_model,
            config=config,
        )
    except Exception as exc:
        logger.error(
            "Generation failed for entity='%s' lang='%s': %s",
            entity,
            target_language,
            exc,
        )
        return None

    score = judge_out.overall_score if judge_out else 0

    if not text:
        logger.warning(
            "No text generated for entity='%s' lang='%s'", entity, target_language
        )
        return None

    if score < min_score:
        logger.warning(
            "Discarding entity='%s' lang='%s' — score %d < min_acceptable_score %d",
            entity,
            target_language,
            score,
            min_score,
        )
        return None
    # Uncomment if generating audio in the pipeline    
    #lang_name = config.languages["language_names"][target_language]
    #source_lang = config.languages.get("source", "en")
    # ── Phoneme generation ──
    phoneme_data = generate_phoneme(entity, language=target_language)

    """audio_results = _generate_audio_with_cloning(
        audio_gen=audio_gen,
        text_sample=TextSample(
            text=text,
            named_entity=entity,
            language_1=target_language,
            language_2=source_lang,
            entity_category=entity_type,
            sample_id=sample_id,
        ),
        language_pair=LanguagePair(
            main_lang=target_language,
            entity_lang=source_lang,
            main_lang_name=lang_name,
            entity_lang_name=config.languages["language_names"][source_lang],
        ),
        entity_type=entity_type,
        config=config,
        target_language=target_language,
    )"""

    full_audio_path = None  # audio_results.get("full_text_audio", "")
    entity_audio_path = None  # audio_results.get("named_entity_audio", "")

    # ── Build structured metadata ──
    if not source_file:
        source_file = f"{target_language}_en_english_entities.jsonl"

    conv_steps = []
    for step_dict in history:
        try:
            conv_steps.append(ConversationStep(**step_dict))
        except Exception:
            conv_steps.append(
                ConversationStep(
                    iteration=step_dict.get("iteration", 0),
                    step=step_dict.get("step", "unknown"),
                    prompt=step_dict.get("prompt", ""),
                    raw_response=step_dict.get("raw_response", ""),
                    parsed_response=step_dict.get("parsed_response"),
                )
            )

    sample = SampleMetadata(
        sample_id=sample_id,
        text=text,
        named_entity=entity.lower(),
        entity_category=entity_type,
        language_1=target_language,
        language_2="en",
        full_text_audio_path=full_audio_path or "",
        named_entity_audio_path=entity_audio_path or "",
        source_file=source_file,
        phoneme=phoneme_data,
        persona=persona.to_schema(),
        judge_evaluation=judge_out,
        generation_output=gen_out,
        refinement_output=refine_out,
        intermediate=IntermediateResults(
            total_attempts=1,
            final_score=score,
            conversation_history=conv_steps,
        ),
    )

    _save_intermediate(config, sample_id, sample)

    return sample_id


def _save_intermediate(config: Config, sample_id: str, sample: SampleMetadata):
    inter_dir = Path(
        config.paths.get("intermediate_dir", "data/generated/intermediate")
    )
    inter_dir.mkdir(parents=True, exist_ok=True)
    path = inter_dir / f"{sample_id}.json"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(sample.model_dump_json(indent=2))
