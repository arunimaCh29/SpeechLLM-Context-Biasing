#!/usr/bin/env python3
"""
Script to create metadata CSV for audio files in data_persona/audio folder.

Filename pattern: data_time_language_text.wav
Example: 20260411_084738_it_Nel_mio_ultimo_progetto_di_ric.wav

This script:
1. Scans audio files in data_persona/audio/
2. Loads metadata from JSONL files in data_persona/generated/
3. Creates metadata.csv with file, language, and named_entity columns
"""

import csv
import json
from pathlib import Path
from collections import defaultdict


# Source directory
SOURCE_DIR = Path("data/audio_minimax_6_7")

# Output directory for metadata
OUTPUT_DIR = Path("data/generated_minimax_6_7")

# Generated data directory (contains JSONL files with metadata)
GENERATED_DIR = Path("data/generated_minimax_6_7")

# Supported languages
LANGUAGES = ["de", "es", "fr","it"]



def load_metadata_from_jsonl() -> dict:
    """
    Load metadata from all JSONL files in the generated directory.
    
    Returns a dictionary mapping audio file paths to their named_entity.
    Example: {"data_persona/audio/20260411_093608_fr_En_tant_que_directrice_scienti.wav": "beast"}
    """
    audio_to_entity = {}
    
    # Find all JSONL files in generated directory
    jsonl_files = list(GENERATED_DIR.glob("*_dataset_*.jsonl"))
    
    print(f"Found {len(jsonl_files)} JSONL files in {GENERATED_DIR}")
    
    for jsonl_file in jsonl_files:
        try:
            with open(jsonl_file, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        # Get the full_text_audio_path from the metadata
                        audio_path = data.get("full_text_audio_path", "")
                        named_entity = data.get("named_entity", "")
                        lang = data.get('language_1', '')
                        
                        if audio_path and named_entity:
                            # Store with normalized path (remove data_persona/ prefix if present)
                            normalized_path = audio_path
                            if audio_path.startswith("data/"):
                                normalized_path = audio_path[len("data/audio_minimax_6_7"):]
                            audio_to_entity[normalized_path] = named_entity,lang
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            print(f"Error reading {jsonl_file}: {e}")
    
    print(f"Loaded metadata for {len(audio_to_entity)} audio files")
    return audio_to_entity


def main():
    print(f"Source directory: {SOURCE_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Generated directory: {GENERATED_DIR}")
    print(f"Languages: {LANGUAGES}")
    print("-" * 50)
    
    # Load metadata from JSONL files
    print("\nLoading metadata from JSONL files...")
    audio_to_entity = load_metadata_from_jsonl()
    
    # Get all wav files
    audio_files = list(SOURCE_DIR.glob("*.wav"))
    print(f"\nFound {len(audio_files)} audio files")
    
    # Track statistics
    stats = defaultdict(int)
    metadata_rows = []
    
    # Process each file
    for key, value in audio_to_entity.items():
        
        named_entity, language = value
        
        # Add to metadata (keep original path)
        metadata_rows.append({
            "file": key,
            "language": language,
            "named_entity": named_entity
        })
        
        stats[language] += 1
    
    # Create metadata CSV
    metadata_file = OUTPUT_DIR / "metadata.csv"
    fieldnames = ["file", "language", 'named_entity']
    
    with open(metadata_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata_rows)
    
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Total files processed: {sum(stats.values())}")
    for lang in LANGUAGES:
        print(f"  {lang}: {stats[lang]} files")
    print(f"\nMetadata saved to: {metadata_file}")
    print(f"Total metadata rows: {len(metadata_rows)}")


if __name__ == "__main__":
    main()