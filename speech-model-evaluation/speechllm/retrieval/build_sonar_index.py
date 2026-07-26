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
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np


from speechllm.config.config_loader import load_config
from speechllm.evaluation.jsonl_dataset import load_samples_from_jsonl
from speechllm.logger import get_logger
from speechllm.retrieval.sonar_model import SonarBiasModel

logger = get_logger(__name__, "build_sonar_index.log")

DEFAULT_INDEX_FACTORY = "OPQ32_128,IVF{nlist},PQ32"


def build_faiss_index(
    keys: np.ndarray,
    quantize: bool = True,
    index_factory: str = DEFAULT_INDEX_FACTORY,
) -> faiss.Index:
    """Build a FAISS inner-product index over (already L2-normalized) ``keys``.

    With ``quantize=False`` returns the baseline ``IndexFlatIP``. With quantization, builds
    ``OPQ..,IVF{nlist},PQ..`` via ``index_factory`` and trains it; for entity sets too small
    for PQ k-means it auto-falls back to ``IVF,SQ8`` and finally to flat (guarded on n).
    """
    n, d = keys.shape
    keys = np.ascontiguousarray(keys, dtype=np.float32)
    faiss.normalize_L2(keys)  # cosine via inner product, as today

    if not quantize:
        index = faiss.IndexFlatIP(d)
        index.add(keys)
        return index

    nlist = max(1, min(4096, int(4 * math.sqrt(n))))
    # PQ/OPQ k-means needs ample training points (256 centroids per subquantizer).
    if n < 256:
        if n >= max(39, 4 * nlist):
            factory = f"IVF{nlist},SQ8"
            logger.info(f"Small set (n={n}): falling back to '{factory}'")
            index = faiss.index_factory(d, factory, faiss.METRIC_INNER_PRODUCT)
            index.train(keys)
        else:
            logger.info(f"Tiny set (n={n}): falling back to IndexFlatIP")
            index = faiss.IndexFlatIP(d)
        index.add(keys)
        return index

    factory = index_factory.format(nlist=nlist)
    logger.info(f"Building quantized index '{factory}' (n={n}, d={d})")
    index = faiss.index_factory(d, factory, faiss.METRIC_INNER_PRODUCT)
    index.train(keys)
    index.add(keys)
    return index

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

    parser.add_argument(
        "--projection-dir",
        type=str,
        default=None,
        help="Dir with the trained text head (text_proj.pt). Omit for raw SONAR.",
    )

    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Build a flat IndexFlatIP instead of a quantized index (baseline)",
    )

    parser.add_argument(
        "--index-factory",
        type=str,
        default=DEFAULT_INDEX_FACTORY,
        help="FAISS index_factory string (use {nlist} placeholder)",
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
    projection_dir: Optional[str] = None,
    quantize: bool = True,
    index_factory: str = DEFAULT_INDEX_FACTORY,
    device: str = "cuda",
) -> tuple:
    """
    Build a FAISS bias-retrieval text index: keys = ``text_proj(SONAR_text(name))``.

    The frozen SONAR text encoder embeds each unique entity name and the trained
    ``text_proj`` head projects it into the contrastive bias space (L2-normalized, so
    inner product == cosine). When ``projection_dir`` is None the head is skipped
    (raw L2-normalized SONAR vectors) as a baseline.

    Returns:
        Tuple of (faiss_index, entities_list)
    """
    config = load_config(config_path) if config_path else None
    retrieval_cfg = config.retrieval if config else {}
    sonar_cfg = retrieval_cfg.get("sonar", {}) if config else {}

    if index_output_path is None:
        index_output_path = sonar_cfg.get("index_output_path", "data/generated/sonar_faiss_index.bin")
    if num_entities is None:
        num_entities = sonar_cfg.get("num_entities", 30)

    # Extract unique entities (text-only: name / phonemes / type).
    entities: List[Dict] = []
    seen_names = set()
    for item in dataset:
        name = item.get(named_entity_column, "")
        if not name or name in seen_names:
            continue
        phoneme = item.get("phoneme", {}) or {}
        seen_names.add(name)
        entities.append({
            "name": name,
            "phonemes": phoneme.get("ipa", "") if isinstance(phoneme, dict) else "",
            "type": item.get("entity_category", "UNKNOWN"),
        })

    if not entities:
        logger.warning("No entities found in dataset")
        return None, []

    logger.info(f"Building text index from {len(entities)} unique entities (quantize={quantize})")

    # keys = text_proj(SONAR_text(name)) in the contrastive space (L2-normalized, so inner
    # product == cosine). With no projection_dir the text head is absent and project_text_np
    # falls back to raw L2-normalized SONAR vectors (baseline). load() logs which path is used.
    model = SonarBiasModel.load(projection_dir, device=device)
    keys = model.project_text_np(
        model.encode_text([e["name"] for e in entities], source_lang=source_lang)
    )

    # Build + persist index.
    faiss_index = build_faiss_index(keys, quantize=quantize, index_factory=index_factory)
    Path(index_output_path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(faiss_index, index_output_path)
    logger.info(f"FAISS index saved to {index_output_path} (ntotal={faiss_index.ntotal})")

    # Keep the _entities.json sidecar exactly as before (name/phonemes/type).
    entities_sidecar = [{"name": e["name"], "phonemes": e["phonemes"], "type": e["type"]} for e in entities]
    entities_path = index_output_path.replace(".bin", "_entities.json")
    with open(entities_path, "w", encoding="utf-8") as f:
        json.dump(entities_sidecar, f, ensure_ascii=False, indent=2)
    logger.info(f"Entities list saved to {entities_path}")

    return faiss_index, entities_sidecar


def build_index_from_jsonl(
    input_path: str,
    output_path: Optional[str] = None,
    named_entity_column: str = "named_entity",
    config_path: Optional[str] = None,
    max_samples: Optional[int] = None,
    projection_dir: Optional[str] = None,
    quantize: bool = True,
    index_factory: str = DEFAULT_INDEX_FACTORY,
) -> tuple:
    """
    Build a FAISS text index from JSONL file(s).

    Args:
        input_path: Path to input JSONL file or directory
        output_path: Output path for FAISS index
        named_entity_column: Column name for entity text
        config_path: Path to config file
        max_samples: Maximum number of samples to load
        projection_dir: Dir with the trained text head (text_proj.pt)
        quantize: Quantize the index (False → IndexFlatIP baseline)
        index_factory: FAISS factory string for the quantized index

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
        projection_dir=projection_dir,
        quantize=quantize,
        index_factory=index_factory,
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
    logger.info(f"Index: text | quantize: {not args.no_quantize}")
    logger.info("=" * 60)

    try:
        faiss_index, entities = build_index_from_jsonl(
            input_path=args.input,
            output_path=output_path,
            named_entity_column=args.entity_column,
            config_path=args.config,
            max_samples=args.max_samples,
            projection_dir=args.projection_dir,
            quantize=not args.no_quantize,
            index_factory=args.index_factory,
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