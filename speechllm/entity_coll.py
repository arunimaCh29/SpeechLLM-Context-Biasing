#!/usr/bin/env python3
"""
Script to load biomedical NER datasets and extract named entities to a JSONL file.
"""

import json
from datasets import load_dataset
from collections import defaultdict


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


def process_bc2gm():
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
        
        for example in split_data:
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
    return list(all_entities)


def process_ncbi_disease():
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
        
        for example in split_data:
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
    return list(all_entities)


def process_bc5cdr():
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
        
        for example in split_data:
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
    return list(all_entities)


def main():
    """Main function to process all datasets and generate JSONL output."""
    
    all_entities = []
    
    # Process each dataset
    all_entities.extend(process_bc2gm())
    all_entities.extend(process_ncbi_disease())
    all_entities.extend(process_bc5cdr())
    
    # Write to JSONL file
    output_file = "named_entities.jsonl"
    print(f"\nWriting {len(all_entities)} entities to {output_file}...")
    
    with open(output_file, "w", encoding="utf-8") as f:
        for entity_text, entity_type, corpus in sorted(all_entities):
            record = {
                "entity": entity_text,
                "entity_type": entity_type,
                "corpus": corpus
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    
    print(f"Done! Output written to {output_file}")
    
    # Print summary statistics
    print("\n=== Summary ===")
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


if __name__ == "__main__":
    main()