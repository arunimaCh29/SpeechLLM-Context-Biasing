#!/usr/bin/env python3
"""
SONAR Index Builder

This script builds a FAISS index from entity data using SONAR text encoder.
It loads samples from JSONL files and creates embeddings for named entities.

Usage:

    # Build index with custom settings
    poetry run python speechllm/retrieval/build_sonar_index.py \
        --input data_persona/generated/ \
        --output data_persona/generated/sonar_faiss_index.bin \
        --config speechllm/config/config.yaml \
        --max-samples 300
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np
import torch


from speechllm.config.config_loader import load_config
from speechllm.evaluation.jsonl_dataset import load_samples_from_jsonl
from speechllm.logger import get_logger

from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline

logger = get_logger(__name__, "build_sonar_index.log")

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Build SONAR FAISS index from entity data"
    )

    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to input JSONL file or directory containing JSONL files",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output path for FAISS index (default: from config or data/generated/sonar_faiss_index.bin)",
    )

    parser.add_argument(
        "--entity-column",
        "-e",
        type=str,
        default="named_entity",
        help="Column name for entity text (default: named_entity)",
    )

    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="speechllm/config/config.yaml",
        help="Config file path (default: speechllm/config/config.yaml)",
    )

    parser.add_argument(
        "--max-samples",
        "-m",
        type=int,
        default=None,
        help="Maximum samples to load (default: all)",
    )

    return parser.parse_args()

def get_input_files(input_path: str) -> List[str]:
    """
    Get list of input JSONL files from path (file or directory).

    Args:
        input_path: Path to input JSONL file or directory

    Returns:
        List of input file paths
    """
    if os.path.isfile(input_path):
        return [input_path]
    elif os.path.isdir(input_path):
        jsonl_files = []
        for filename in os.listdir(input_path):
            if filename.endswith(".jsonl"):
                jsonl_files.append(os.path.join(input_path, filename))
        return sorted(jsonl_files)
    else:
        raise ValueError(f"Input path does not exist: {input_path}")


def build_index_from_dataset(
    dataset: List[Dict],
    named_entity_column: str = "named_entity",
    config_path: Optional[str] = None,
    index_output_path: Optional[str] = None,
    num_entities: Optional[int] = None,
    source_lang: str = "eng_Latn",
) -> tuple:
    """
    Build FAISS index from dataset's named_entity column using SONAR text encoder.
    
    Args:
        dataset: List of dicts with 'named_entity' column
        named_entity_column: Column name for entity text
        config_path: Path to config file
        index_output_path: Output path for FAISS index (from config if not provided)
        num_entities: Number of entities to return (from config if not provided)
        source_lang: Source language for SONAR encoder (default: eng_Latn)
        
    Returns:
        Tuple of (faiss_index, entities_list)
    """
    config = load_config(config_path) if config_path else None
    retrieval_cfg = config.retrieval if config else {}
    sonar_cfg = retrieval_cfg.get("sonar", {}) if config else {}
    
    # Get settings from config
    if index_output_path is None:
        index_output_path = sonar_cfg.get("index_output_path", "data/generated/sonar_faiss_index.bin")
    if num_entities is None:
        num_entities = sonar_cfg.get("num_entities", 30)

    
    # Extract entity names
    entities = []
    seen_names = set()
    for item in dataset:
        entity_name = item.get(named_entity_column, "")
        logger.debug(item.keys)
        if entity_name and entity_name not in seen_names:
            seen_names.add(entity_name)
            entities.append({
                "name": entity_name,
                "phonemes": item.get("phoneme", []).get('ipa',''),
                "type": item.get("entity_category", "UNKNOWN"),
            })
    
    if not entities:
        logger.warning("No entities found in dataset")
        return None, []
    
    logger.info(f"Building index from {len(entities)} unique entities using SONAR text encoder")
    
    # Initialize SONAR text encoder
    text_encoder = TextToEmbeddingModelPipeline(
        encoder="text_sonar_basic_encoder",
        tokenizer="text_sonar_basic_encoder",
        device=torch.device("cuda"),
        dtype=torch.float16,
    )
    
    # Encode all entity names using the provided encoding pattern
    texts = [e["name"] for e in entities]
    with torch.no_grad():
        embeddings = text_encoder.predict(
            texts,
            source_lang=source_lang
        )
    # Normalize using torch for L2 normalization
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
    embeddings = embeddings.cpu().numpy().astype('float32')
    
    # Build FAISS index (Inner Product index for normalized vectors)
    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)
    
    # Save index
    Path(index_output_path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(faiss_index, index_output_path)
    logger.info(f"FAISS index saved to {index_output_path}")
    
    # Also save entities list as JSON for later use
    entities_path = index_output_path.replace(".bin", "_entities.json")
    with open(entities_path, "w", encoding="utf-8") as f:
        json.dump(entities, f, ensure_ascii=False, indent=2)
    logger.info(f"Entities list saved to {entities_path}")
    
    return faiss_index, entities


def build_index_from_jsonl(
    input_path: str,
    output_path: Optional[str] = None,
    named_entity_column: str = "named_entity",
    config_path: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> tuple:
    """
    Build FAISS index from JSONL file(s).
    
    Args:
        input_path: Path to input JSONL file or directory
        output_path: Output path for FAISS index
        named_entity_column: Column name for entity text
        config_path: Path to config file
        language_codes: Optional list of language codes to filter
        max_samples: Maximum number of samples to load
        
    Returns:
        Tuple of (faiss_index, entities_list)
    """
    # Get list of input files
    input_files = get_input_files(input_path)
    
    if not input_files:
        raise ValueError(f"No JSONL files found in: {input_path}")
    
    logger.info(f"Found {len(input_files)} input file(s)")
    for f in input_files:
        logger.info(f"  - {f}")
    
    # Load samples from all files
    all_samples = []
    for input_file in input_files:
        logger.info(f"Loading samples from: {input_file}")
        samples = load_samples_from_jsonl(
            jsonl_path=input_file,
            max_samples=max_samples,
        )
        all_samples.extend(samples)
        logger.info(f"  Loaded {len(samples)} samples (total: {len(all_samples)})")
    
    logger.info(f"Total samples loaded: {len(all_samples)}")
    
    # Build index
    return build_index_from_dataset(
        dataset=all_samples,
        named_entity_column=named_entity_column,
        config_path=config_path,
        index_output_path=output_path,
    )



def main():
    """Main entry point for index building."""
    args = parse_args()
    
    # Load config for default settings
    config = None
    if os.path.exists(args.config):
        config = load_config(args.config)
        logger.info(f"Loaded config from: {args.config}")
    else:
        logger.warning(f"Config file not found: {args.config}, using defaults")
    
    # Get output path from args or config
    output_path = args.output
    if output_path is None and config:
        retrieval_cfg = config.retrieval if hasattr(config, 'retrieval') else {}
        sonar_cfg = retrieval_cfg.get("sonar", {}) if retrieval_cfg else {}
        output_path = sonar_cfg.get("index_output_path", "data/generated/sonar_faiss_index.bin")
    
    logger.info("=" * 60)
    logger.info("SONAR Index Builder")
    logger.info("=" * 60)
    logger.info(f"Input path: {args.input}")
    logger.info(f"Output path: {output_path}")
    logger.info(f"Entity column: {args.entity_column}")
    logger.info(f"Config: {args.config}")
    logger.info(f"Max samples: {args.max_samples}")
    logger.info("=" * 60)
    
    try:
        faiss_index, entities = build_index_from_jsonl(
            input_path=args.input,
            output_path=output_path,
            named_entity_column=args.entity_column,
            config_path=args.config,
            max_samples=args.max_samples,
        )
        
        logger.info("=" * 60)
        logger.info(f"Index built successfully!")
        logger.info(f"Total entities: {len(entities)}")
        logger.info(f"Index dimension: {faiss_index.d if faiss_index else 'N/A'}")
        logger.info(f"Index saved to: {output_path}")
        logger.info("=" * 60)
        
        return 0
        
    except Exception as e:
        logger.error(f"Error building index: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    main()