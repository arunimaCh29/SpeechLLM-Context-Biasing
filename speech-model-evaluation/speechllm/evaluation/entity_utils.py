"""
Utility functions for entity collection and processing.

This module provides functions for collecting named entities with high
NE-WER (Named Entity Word Error Rate) from evaluation results.
"""

import json
import logging
from typing import Dict, Set

logger = logging.getLogger(__name__)


def get_high_nwer_entities(result_file: str, threshold: float = 0.1) -> Set[str]:
    """
    Read result file and filter named entities with NE-WER above threshold.

    Args:
        result_file: Path to JSONL file containing evaluation results
        threshold: NE-WER threshold (default: 0.1)

    Returns:
        Set of unique named entities with NE-WER > threshold
    """
    high_nwer_entities = set()

    try:
        with open(result_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    result = json.loads(line)
                    named_entity = result.get("named_entity")
                    named_entity_wer = result.get("ne_wer")

                    if named_entity is not None and named_entity_wer is not None:
                        char_er = named_entity_wer.get("char_er")
                        if char_er is not None and char_er > threshold:
                            high_nwer_entities.add(named_entity)
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse line: {line}, error: {e}")
                    continue
    except FileNotFoundError:
        logger.error(f"Result file not found: {result_file}")
        return set()
    except Exception as e:
        logger.error(f"Error reading result file: {e}")
        return set()

    logger.info(f"Found {len(high_nwer_entities)} entities with NE-WER > {threshold}")
    return high_nwer_entities


def format_context_entities(entities: Set[str]) -> str:
    """
    Format a set of entities into a comma-separated string for context prompts.

    Args:
        entities: Set of named entities

    Returns:
        Comma-separated string of entities
    """
    return ", ".join(sorted(entities))


def get_entity_phoneme_dict_from_results(result_file: str, threshold: float = 0.1) -> Dict[str, str]:
    """
    Read evaluation result file and extract entity:phoneme dictionary for high NE-WER entities.

    Args:
        result_file: Path to JSONL file containing evaluation results
        threshold: NE-WER threshold (default: 0.1)

    Returns:
        Dictionary mapping entity names to their IPA phonemes
    """
    entity_phoneme_dict = {}

    try:
        with open(result_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    result = json.loads(line)
                    named_entity = result.get("named_entity")
                    named_entity_wer = result.get("ne_wer")
                    phoneme_data = result.get("phoneme", {})

                    # Get IPA from phoneme data
                    ipa = phoneme_data.get("ipa", "") if isinstance(phoneme_data, dict) else ""

                    if named_entity is not None and named_entity_wer is not None and ipa:
                        char_er = named_entity_wer.get("char_er")
                        if char_er is not None and char_er > threshold:
                            entity_phoneme_dict[named_entity] = ipa
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse line: {line}, error: {e}")
                    continue
    except FileNotFoundError:
        logger.error(f"Result file not found: {result_file}")
        return {}
    except Exception as e:
        logger.error(f"Error reading result file: {e}")
        return {}

    logger.info(f"Extracted phonemes for {len(entity_phoneme_dict)} high NE-WER entities")
    return entity_phoneme_dict


def load_sample_phoneme_context_from_log(log_path: str) -> Dict[str, str]:
    """Map sample_id -> phoneme-annotated entity string from a retrieval log.

    Reads a ``retrieval_log_bias_<label>.jsonl`` produced during a retrieval-bias
    decode (each line: ``sample_id``, ``retrieved_entities`` with ``name`` and
    ``phonemes``) and formats every sample's retrieved entities as
    ``"name: phonemes"`` comma-joined, matching the live-retrieval phoneme-prompt
    formatting in ``ray_inference.TranscriptionActor.transcribe`` so a replayed
    log and a live-retrieval phoneme run are directly comparable.

    Returns:
        Dict mapping sample_id to its formatted entity string. Samples with no
        logged entities are simply absent from the dict.
    """
    sample_context: Dict[str, str] = {}
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse line in {log_path}: {e}")
                continue
            sample_id = entry.get("sample_id")
            entities = entry.get("retrieved_entities") or []
            if not sample_id or not entities:
                continue
            lines = [f"{e['name']}: {e.get('phonemes', '')}" for e in entities]
            sample_context[sample_id] = ",".join(lines)
    return sample_context


def format_context_entities_with_phoneme(entity_phoneme_dict: Dict[str, str]) -> str:
    """
    Format entity:phoneme dictionary into a string for context prompts with phoneme.

    Args:
        entity_phoneme_dict: Dictionary mapping entity names to their IPA phonemes

    Returns:
        Formatted string like "entity1 [phoneme1], entity2 [phoneme2], ..."
    """
    formatted_parts = []
    for entity in sorted(entity_phoneme_dict.keys()):
        ipa = entity_phoneme_dict[entity]
        if ipa:
            formatted_parts.append(f"{entity}:{ipa}")
        else:
            formatted_parts.append(entity)
    return ", ".join(formatted_parts)