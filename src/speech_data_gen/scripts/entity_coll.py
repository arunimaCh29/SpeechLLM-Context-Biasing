#!/usr/bin/env python3
"""
Script to load biomedical NER datasets and extract named entities to a JSONL file.
"""

import json
import os
import shutil
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

# --- MELD (kgnlp/meld-open) datasets -----------------------------------------

MELD_OPEN_DATASET = "kgnlp/meld-open"

# Universal NER — English treebanks -> PER / ORG / LOC.
UNER_EN_CONFIGS = ["en_ewt", "en_pud"]
UNER_LABEL_MAP = {"PER": "PER", "ORG": "ORG", "LOC": "LOC"}

# MultiCoNER v2 (English): fine-grained -> coarse target tags the three
# remaining medical fine types collapse into a single MEDICAL_CONCEPT tag.
MULTICONER_LABEL_MAP = {
    # Person
    "Scientist": "PER", "Artist": "PER", "Athlete": "PER", "Politician": "PER",
    "Cleric": "PER", "SportsManager": "PER", "OtherPER": "PER",
    # Group -> ORG
    "MusicalGRP": "ORG", "PublicCorp": "ORG", "PrivateCorp": "ORG",
    "AerospaceManufacturer": "ORG", "SportsGRP": "ORG", "CarManufacturer": "ORG",
    "ORG": "ORG",
    # Location
    "Facility": "LOC", "OtherLOC": "LOC", "HumanSettlement": "LOC", "Station": "LOC",
    # Medical
    "Disease": "DISEASE", "Medication/Vaccine": "DRUG",
    "MedicalProcedure": "MEDICAL_CONCEPT", "AnatomicalStructure": "MEDICAL_CONCEPT",
    "Symptom": "MEDICAL_CONCEPT",
}

# BioRED -> GENE / DISEASE / CHEMICAL / SPECIES (Variant and CellLine folded into
# GENE). Any label not listed here is dropped.
BIORED_LABEL_MAP = {
    "GeneOrGeneProduct": "GENE",
    "DiseaseOrPhenotypicFeature": "DISEASE",
    "ChemicalEntity": "CHEMICAL",
    "SequenceVariant": "GENE",
    "OrganismTaxon": "SPECIES",
    "CellLine": "GENE",
}


# --- Restricted MELD datasets (fetched with the meld-data CLI) ----------------
# CoNLL-2003, EBM-NLP and MIT-Movie are not redistributable via kgnlp/meld-open,
# so they are downloaded with the isolated `meld-data` tool (pipx) and converted
# to the same HF layout, then read through the same span extractor.
MELD_RESTRICTED_DATASETS = ["CoNLL-2003", "EBM-NLP", "MIT-Movie"]
MELD_RESTRICTED_CACHE = Path("data/.cache/meld_restricted")

# CoNLL-2003 -> PER / ORG / LOC (MISC is dropped).
CONLL2003_LABEL_MAP = {
    "PER": "PER", "PERSON": "PER",
    "ORG": "ORG", "ORGANIZATION": "ORG", "ORGANISATION": "ORG",
    "LOC": "LOC", "LOCATION": "LOC",
}

# EBM-NLP fine-grained ("granular") PICO subtypes are labelled "<Layer> <Subtype>"
# (e.g. "Intervention Drug"). Only the clinical drug/condition subtypes are kept
# (-> DRUG / DISEASE); every other PICO subtype is dropped.
EBM_NLP_LABEL_MAP = {"Intervention Drug": "DRUG", "Participant Condition": "DISEASE"}

# MIT-Movie: only actors/directors are kept (-> PER); the "simple" subset
# uppercases labels, the "complex" subset title-cases them. Every other slot is
# dropped.
MIT_MOVIE_LABEL_MAP = {
    "Actor": "PER", "ACTOR": "PER", "Director": "PER", "DIRECTOR": "PER",
}


def extract_entities_bc2gm_ncbi(tokens, ner_tags, entity_type):
    """
    Extract named entities from BC2GM and NCBI Disease datasets.
    Tag scheme: 0=O, 1=B-Entity (first token), 2=I-Entity (subsequent tokens)
    Tag 1 followed by consecutive 2s form a single entity.
    """
    entities = []
    current_entity_tokens = []

    for token, tag in zip(tokens, ner_tags):
        if tag == 1:  # B- tag (first token of entity)
            # Save previous entity if exists
            if current_entity_tokens:
                entity_text = " ".join(current_entity_tokens)
                entities.append((entity_text, entity_type))
            # Start new entity
            current_entity_tokens = [token]
        elif tag == 2:  # I- tag (continuation token)
            # Only continue if we have an active entity
            if current_entity_tokens:
                current_entity_tokens.append(token)
            # If no active entity, ignore orphan I- tag
        else:  # O tag (tag == 0)
            if current_entity_tokens:
                entity_text = " ".join(current_entity_tokens)
                entities.append((entity_text, entity_type))
                current_entity_tokens = []

    # Don't forget the last entity
    if current_entity_tokens:
        entity_text = " ".join(current_entity_tokens)
        entities.append((entity_text, entity_type))

    return entities


def extract_entities_bc5cdr(tokens, ner_tags):
    """
    Extract named entities from BC5CDR dataset.
    Tag scheme: 0=O, 1=B-Chemical, 2=B-Disease, 3=I-Disease, 4=I-Chemical

    B-Chemical (1) followed by I-Chemical (4) form one CHEMICAL entity.
    B-Disease (2) followed by I-Disease (3) form one DISEASE entity.
    """
    entities = []
    current_entity_tokens = []
    current_entity_type = None

    for token, tag in zip(tokens, ner_tags):
        if tag == 0:  # O tag
            if current_entity_tokens:
                entity_text = " ".join(current_entity_tokens)
                entities.append((entity_text, current_entity_type))
                current_entity_tokens = []
                current_entity_type = None
        elif tag == 1:  # B-Chemical
            # Save previous entity if exists
            if current_entity_tokens:
                entity_text = " ".join(current_entity_tokens)
                entities.append((entity_text, current_entity_type))
            # Start new Chemical entity
            current_entity_tokens = [token]
            current_entity_type = "CHEMICAL"
        elif tag == 2:  # B-Disease
            # Save previous entity if exists
            if current_entity_tokens:
                entity_text = " ".join(current_entity_tokens)
                entities.append((entity_text, current_entity_type))
            # Start new Disease entity
            current_entity_tokens = [token]
            current_entity_type = "DISEASE"
        elif tag == 3:  # I-Disease
            # Continue only if current entity is DISEASE
            if current_entity_tokens and current_entity_type == "DISEASE":
                current_entity_tokens.append(token)
        elif tag == 4:  # I-Chemical
            # Continue only if current entity is CHEMICAL
            if current_entity_tokens and current_entity_type == "CHEMICAL":
                current_entity_tokens.append(token)

    # Don't forget the last entity
    if current_entity_tokens:
        entity_text = " ".join(current_entity_tokens)
        entities.append((entity_text, current_entity_type))

    return entities


# Global dedup ledger for one run: normalized (entity, entity_type) keys already
# written, so the same entity from a different corpus is not duplicated. Reset in
# main() before collection starts.
_SEEN_ENTITIES = set()


def normalize_entity(entity_text):
    """Casefolded, NFKC-normalized, whitespace-collapsed key used for global,
    case-insensitive dedup (so 'Aspirin' and 'aspirin' count as one entity)."""
    normalized = unicodedata.normalize("NFKC", entity_text).casefold()
    return " ".join(normalized.split())


def save_entities_to_file(entities, filename, mode="w"):
    """Append entities to a JSONL file with global dedup across all corpora: an
    (entity, entity_type) pair already written this run (matched case- and
    Unicode-insensitively) is skipped. Returns the triples actually written."""
    written = []
    with open(filename, mode, encoding="utf-8") as f:
        for entity_text, entity_type, corpus in sorted(entities):
            key = (normalize_entity(entity_text), entity_type)
            if key in _SEEN_ENTITIES:
                continue
            _SEEN_ENTITIES.add(key)
            record = {
                "entity": entity_text,
                "entity_type": entity_type,
                "corpus": corpus,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written.append((entity_text, entity_type, corpus))
    return written


def extract_meld_entities(text, ner, label_map):
    """Yield (entity_text, tag) pairs from MELD's span annotations, keeping only
    labels present in `label_map` (every other label/tag is dropped).

    Each MELD span entry is {"label": str, "spans": [{"start", "stop"}, ...]}
    whose offsets index into `text`. `ner` may be a list (hub) or a numpy array
    (parquet), so emptiness is checked with `is None` rather than truthiness."""
    if ner is None:
        return
    for entry in ner:
        tag = label_map.get(entry.get("label"))
        if not tag:
            continue

        entity_text = " ".join(
            text[span["start"]:span["stop"]] for span in entry.get("spans", [])
        ).strip()
        if entity_text:
            yield entity_text, tag


def process_meld_subset(subset, label_map, corpus_tag, output_file, span_field="ner"):
    """Load one open MELD subset from the kgnlp/meld-open hub and append its
    extracted entities to `output_file`."""
    print(f"Loading MELD subset '{subset}' from {MELD_OPEN_DATASET}...")
    try:
        data = load_dataset(MELD_OPEN_DATASET, subset)
    except Exception as e:
        print(f"Error loading MELD subset '{subset}': {e}")
        return []

    all_entities = set()
    for split_name in data:
        split_data = data[split_name]
        print(f"  Processing {split_name} split ({len(split_data)} examples)...")

        for example in tqdm(split_data, desc=f"  {split_name}"):
            text = example.get("text", "")
            ner = example.get(span_field)
            for entity_text, tag in extract_meld_entities(text, ner, label_map):
                all_entities.add((entity_text, tag, corpus_tag))

    print(f"  Found {len(all_entities)} unique entities")
    written = save_entities_to_file(list(all_entities), output_file, mode="a")
    print(f"  Appended {len(written)} entities to {output_file}")
    return written


def ensure_meld_restricted(cache_dir=MELD_RESTRICTED_CACHE):
    """Download the license-restricted MELD datasets with the isolated meld-data
    CLI. Returns the `<cache>/meld` directory (holding one subdir per dataset as
    raw parquet), or None if meld-data is unavailable or the download failed
    (e.g. CoNLL-2003 needs the Reuters corpus supplied manually)."""
    meld_dir = cache_dir / "meld"
    if meld_dir.exists():
        return meld_dir

    if shutil.which("meld-data") is None:
        print("meld-data CLI not found; install it with `pipx install meld-data` to "
              "collect CoNLL-2003 / EBM-NLP / MIT-Movie. Skipping these datasets.")
        return None

    try:
        subprocess.run(
            ["meld-data", "download", "-v", "info",
             "--datasets", ",".join(MELD_RESTRICTED_DATASETS), str(cache_dir)],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"meld-data download failed: {e}. See the MELD docs for restricted-"
              "dataset (e.g. Reuters) setup. Skipping these datasets.")
        return None

    return meld_dir if meld_dir.exists() else None


def process_meld_parquet(rel_path, label_map, corpus_tag, output_file, meld_dir,
                         span_field="ner"):
    """Extract entities from a downloaded restricted MELD dataset stored as raw
    parquet at `<meld_dir>/<rel_path>/*.parquet` (meld-data's `hf` converter is
    unused because it errors without a card template)."""
    import pandas as pd

    files = sorted((Path(meld_dir) / rel_path).glob("*.parquet"))
    if not files:
        print(f"No parquet files for MELD '{rel_path}' under {meld_dir}; skipping.")
        return []

    all_entities = set()
    for parquet_file in files:
        df = pd.read_parquet(parquet_file)
        if span_field not in df.columns or "text" not in df.columns:
            print(f"  {parquet_file.name}: no '{span_field}'/'text' column; skipping.")
            continue
        print(f"  Processing {parquet_file.name} ({len(df)} examples)...")
        for text, ner in tqdm(zip(df["text"], df[span_field]), total=len(df),
                              desc=f"  {parquet_file.stem}"):
            for entity_text, tag in extract_meld_entities(text, ner, label_map):
                all_entities.add((entity_text, tag, corpus_tag))

    print(f"  Found {len(all_entities)} unique entities")
    written = save_entities_to_file(list(all_entities), output_file, mode="a")
    print(f"  Appended {len(written)} entities to {output_file}")
    return written


def process_universal_ner(output_file="named_entities.jsonl"):
    """Universal NER (English treebanks) via MELD -> PER / ORG / LOC."""
    entities = []
    for config in UNER_EN_CONFIGS:
        entities.extend(process_meld_subset(
            f"UniversalNER--{config}", UNER_LABEL_MAP,
            f"UNIVERSAL_NER_{config.upper()}", output_file))
    return entities


def process_multiconer(output_file="named_entities.jsonl"):
    """MultiCoNER v2 (English) via MELD, fine-grained -> coarse target tags."""
    return process_meld_subset(
        "MultiCoNER--English (EN)", MULTICONER_LABEL_MAP,
        "MULTICONER_V2_EN", output_file)


def process_biored(output_file="named_entities.jsonl"):
    """BioRED via MELD -> GENE / DISEASE / CHEMICAL / SPECIES."""
    return process_meld_subset(
        "BioRED", BIORED_LABEL_MAP, "BIORED", output_file)


def process_conll2003(output_file="named_entities.jsonl"):
    """CoNLL-2003 via the restricted meld-data download -> PER / ORG / LOC."""
    meld_dir = ensure_meld_restricted()
    if meld_dir is None:
        return []
    return process_meld_parquet(
        "CoNLL-2003", CONLL2003_LABEL_MAP, "CONLL2003", output_file, meld_dir)


def process_ebm_nlp(output_file="named_entities.jsonl"):
    """EBM-NLP via the restricted meld-data download -> DRUG / DISEASE.

    Uses the fine-grained `granular` tagset (coarse P/I/O is in `broad`); only
    the Intervention-Drug and Participant-Condition subtypes are kept."""
    meld_dir = ensure_meld_restricted()
    if meld_dir is None:
        return []
    return process_meld_parquet(
        "EBM-NLP", EBM_NLP_LABEL_MAP, "EBM_NLP", output_file, meld_dir,
        span_field="granular")


def process_mit_movie(output_file="named_entities.jsonl"):
    """MIT-Movie (simple + complex subsets) via the restricted meld-data download
    -> PER (actors/directors only)."""
    meld_dir = ensure_meld_restricted()
    if meld_dir is None:
        return []
    entities = []
    for sub in ("simple", "complex"):
        entities.extend(process_meld_parquet(
            f"MIT-Movie/{sub}", MIT_MOVIE_LABEL_MAP, f"MIT_MOVIE_{sub.upper()}",
            output_file, meld_dir))
    return entities


def process_bc2gm(output_file="named_entities.jsonl"):
    """Load and process BC2GM corpus."""
    dataset_name = "spyysalo/bc2gm_corpus"
    print(f"Loading {dataset_name}...")

    try:
        dataset = load_dataset(dataset_name, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading {dataset_name}: {e}")
        return []

    all_entities = set()

    for split_name in dataset:
        split_data = dataset[split_name]
        print(f"  Processing {split_name} split ({len(split_data)} examples)...")

        for example in tqdm(split_data, desc=f"  {split_name}"):
            tokens = example.get("tokens", [])
            ner_tags = example.get("ner_tags", [])

            if not tokens or not ner_tags:
                continue

            entities = extract_entities_bc2gm_ncbi(tokens, ner_tags, "GENE")

            for entity_text, entity_type in entities:
                entity_text = entity_text.strip()
                if entity_text:
                    all_entities.add((entity_text, entity_type, "BC2GM"))

    print(f"  Found {len(all_entities)} unique entities")

    # Save progress
    written = save_entities_to_file(list(all_entities), output_file, mode="w")
    print(f"  Saved {len(written)} entities to {output_file}")

    return written


def process_ncbi_disease(output_file="named_entities.jsonl"):
    """Load and process NCBI Disease corpus."""
    dataset_name = "ncbi_disease"
    print(f"Loading {dataset_name}...")

    try:
        dataset = load_dataset(dataset_name, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading {dataset_name}: {e}")
        return []

    all_entities = set()

    for split_name in dataset:
        split_data = dataset[split_name]
        print(f"  Processing {split_name} split ({len(split_data)} examples)...")

        for example in tqdm(split_data, desc=f"  {split_name}"):
            tokens = example.get("tokens", [])
            ner_tags = example.get("ner_tags", [])

            if not tokens or not ner_tags:
                continue

            entities = extract_entities_bc2gm_ncbi(tokens, ner_tags, "DISEASE")

            for entity_text, entity_type in entities:
                entity_text = entity_text.strip()
                if entity_text:
                    all_entities.add((entity_text, entity_type, "NCBI_DISEASE"))

    print(f"  Found {len(all_entities)} unique entities")

    # Save progress (append mode)
    written = save_entities_to_file(list(all_entities), output_file, mode="a")
    print(f"  Appended {len(written)} entities to {output_file}")

    return written


def process_bc5cdr(output_file="named_entities.jsonl"):
    """Load and process BC5CDR corpus."""
    dataset_name = "tner/bc5cdr"
    print(f"Loading {dataset_name}...")

    try:
        dataset = load_dataset(dataset_name, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading {dataset_name}: {e}")
        return []

    all_entities = set()

    for split_name in dataset:
        split_data = dataset[split_name]
        print(f"  Processing {split_name} split ({len(split_data)} examples)...")

        for example in tqdm(split_data, desc=f"  {split_name}"):
            tokens = example.get("tokens", [])
            ner_tags = example.get("tags", [])

            if not tokens or not ner_tags:
                continue

            entities = extract_entities_bc5cdr(tokens, ner_tags)

            for entity_text, entity_type in entities:
                entity_text = entity_text.strip()
                if entity_text:
                    all_entities.add((entity_text, entity_type, "BC5CDR"))

    print(f"  Found {len(all_entities)} unique entities")

    # Save progress (append mode)
    written = save_entities_to_file(list(all_entities), output_file, mode="a")
    print(f"  Appended {len(written)} entities to {output_file}")

    return written


def process_wikiann(output_file="named_entities.jsonl"):
    """Load and process WikiAnn corpus for English subset."""
    dataset_name = "unimelb-nlp/wikiann"
    lang = "en"
    print(f"Loading {dataset_name} for language '{lang}'...")

    try:
        dataset = load_dataset(dataset_name, lang)
    except Exception as e:
        print(f"Error loading {dataset_name}: {e}")
        return []

    all_entities = set()

    for split_name in dataset:
        split_data = dataset[split_name]
        print(f"  Processing {split_name} split ({len(split_data)} examples)...")

        for example in tqdm(split_data, desc=f"  {split_name}"):
            spans = example.get("spans", [])

            if not spans:
                continue

            # Extract entities from spans (format: "entity_type:entity_text")
            for span in spans:
                if ":" in span:
                    entity_type, entity_text = span.split(":", 1)
                    entity_text = entity_text.strip()
                    entity_type = entity_type.strip()

                    if entity_text and entity_type:
                        all_entities.add((entity_text, entity_type, "WIKIANN"))

    print(f"  Found {len(all_entities)} unique entities")

    # Save progress (append mode)
    written = save_entities_to_file(list(all_entities), output_file, mode="a")
    print(f"  Appended {len(written)} entities to {output_file}")

    return written


def main():
    """Main function to process all datasets and generate JSONL output."""

    output_file = "/home/vscode/speech-data-gen/data/entities_new/named_entities.jsonl"

    # Remove existing file if it exists
    if os.path.exists(output_file):
        os.remove(output_file)
        print(f"Removed existing {output_file}")
    else:
        os.makedirs(os.path.dirname(output_file),exist_ok=True)

    # Reset the global dedup ledger for this run.
    _SEEN_ENTITIES.clear()

    print(f"\nProcessing datasets and saving to {output_file}...")

    # Process each dataset with progress tracking
    datasets_to_process = [
        ("BC2GM", process_bc2gm),
        ("NCBI Disease", process_ncbi_disease),
        ("BC5CDR", process_bc5cdr),
        ("WikiAnn", process_wikiann),
        ("Universal NER (EN)", process_universal_ner),
        ("MultiCoNER v2 (EN)", process_multiconer),
        ("BioRED", process_biored),
        ("CoNLL-2003", process_conll2003),
        ("EBM-NLP", process_ebm_nlp),
        ("MIT-Movie", process_mit_movie),
    ]

    all_entities = []

    for dataset_name, process_func in tqdm(
        datasets_to_process, desc="Processing datasets"
    ):
        print(f"\n=== Processing {dataset_name} ===")
        entities = process_func(output_file)
        all_entities.extend(entities)

    print("\n=== Summary ===")
    print(f"Total entities collected: {len(all_entities)}")

    # Print summary statistics
    corpus_counts = defaultdict(int)
    type_counts = defaultdict(int)

    for entity_text, entity_type, corpus in all_entities:
        corpus_counts[corpus] += 1
        type_counts[entity_type] += 1

    print("\nEntities per corpus:")
    for corpus, count in sorted(corpus_counts.items()):
        print(f"  {corpus}: {count}")

    print("\nEntities per type:")
    for entity_type, count in sorted(type_counts.items()):
        print(f"  {entity_type}: {count}")

    print(f"\nDone! All entities saved to {output_file}")


if __name__ == "__main__":
    main()
