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
SOURCE_DIR = Path("data_persona/audio")

# Output directory for metadata
OUTPUT_DIR = Path("data_persona")

# Generated data directory (contains JSONL files with metadata)
GENERATED_DIR = Path("data_persona/generated")

# Supported languages
LANGUAGES = ["de", "es", "fr","it"]


def parse_filename(filename: str) -> str:
    """
    Parse filename to extract language code.
    Pattern: data_time_language_text.wav
    Example: 20260411_084738_it_Nel_mio_ultimo_progetto_di_ric.wav
    
    Returns language code (de, es, fr, it) or empty string if not found
    """
    # Remove .wav extension
    name_without_ext = filename.replace(".wav", "")
    
    # Split by underscore
    parts = name_without_ext.split("_")
    
    # Language is the 3rd part (index 2)
    if len(parts) >= 3:
        language = parts[2]
        if language in LANGUAGES:
            return language
    
    return ""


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
                        
                        if audio_path and named_entity:
                            # Store with normalized path (remove data_persona/ prefix if present)
                            normalized_path = audio_path
                            if audio_path.startswith("data_persona/"):
                                normalized_path = audio_path[len("data_persona/"):]
                            audio_to_entity[normalized_path] = named_entity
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
    for audio_file in audio_files:
        filename = audio_file.name
        
        # Parse filename to get language
        language = parse_filename(filename)
        
        # Check if language is supported
        if language not in LANGUAGES:
            print(f"Skipping unsupported language '{language}': {filename}")
            continue
        
        # Get named entity from loaded metadata
        audio_path = f"audio/{filename}"
        named_entity = audio_to_entity.get(audio_path, "")
        
        # Add to metadata (keep original path)
        metadata_rows.append({
            "file": audio_path,
            "language": language,
            "named_entity": named_entity
        })
        
        stats[language] += 1
    
    # Create metadata CSV
    metadata_file = OUTPUT_DIR / "metada.csv"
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