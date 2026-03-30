#!/usr/bin/env python3
"""
Script to load biomedical NER datasets and extract named entities to a JSONL file.
"""

import json
import os
from collections import defaultdict

from datasets import load_dataset
from tqdm import tqdm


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


def save_entities_to_file(entities, filename, mode="w"):
    """Save entities to a JSONL file."""
    with open(filename, mode, encoding="utf-8") as f:
        for entity_text, entity_type, corpus in sorted(entities):
            record = {
                "entity": entity_text,
                "entity_type": entity_type,
                "corpus": corpus,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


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
        print(
            f"  Processing {split_name} split ({len(split_data)} examples)..."
        )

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
    entities_list = list(all_entities)
    save_entities_to_file(entities_list, output_file, mode="w")
    print(f"  Saved {len(entities_list)} entities to {output_file}")

    return entities_list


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
        print(
            f"  Processing {split_name} split ({len(split_data)} examples)..."
        )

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
    entities_list = list(all_entities)
    save_entities_to_file(entities_list, output_file, mode="a")
    print(f"  Appended {len(entities_list)} entities to {output_file}")

    return entities_list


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
        print(
            f"  Processing {split_name} split ({len(split_data)} examples)..."
        )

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
    entities_list = list(all_entities)
    save_entities_to_file(entities_list, output_file, mode="a")
    print(f"  Appended {len(entities_list)} entities to {output_file}")

    return entities_list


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
        print(
            f"  Processing {split_name} split ({len(split_data)} examples)..."
        )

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
    entities_list = list(all_entities)
    save_entities_to_file(entities_list, output_file, mode="a")
    print(f"  Appended {len(entities_list)} entities to {output_file}")

    return entities_list


def main():
    """Main function to process all datasets and generate JSONL output."""

    output_file = "named_entities.jsonl"

    # Remove existing file if it exists
    if os.path.exists(output_file):
        os.remove(output_file)
        print(f"Removed existing {output_file}")

    print(f"\nProcessing datasets and saving to {output_file}...")

    # Process each dataset with progress tracking
    datasets_to_process = [
        ("BC2GM", process_bc2gm),
        ("NCBI Disease", process_ncbi_disease),
        ("BC5CDR", process_bc5cdr),
        ("WikiAnn", process_wikiann),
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
