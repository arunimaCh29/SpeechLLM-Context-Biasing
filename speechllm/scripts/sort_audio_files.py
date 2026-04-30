#!/usr/bin/env python3
"""
Script to create metadata CSV for audio files in data_persona/audio folder.

Filename pattern: data_time_language_text.wav
Example: 20260411_084738_it_Nel_mio_ultimo_progetto_di_ric.wav

This script:
1. Scans audio files in data_persona/audio/
2. Creates metadata.csv with file and language columns
"""

import csv
from pathlib import Path
from collections import defaultdict


# Source directory (keep audio files in original location)
SOURCE_DIR = Path("data_persona/audio")

# Output directory for metadata
OUTPUT_DIR = Path("data_persona")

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


def main():
    print(f"Source directory: {SOURCE_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Languages: {LANGUAGES}")
    print("-" * 50)
    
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
        
        # Add to metadata (keep original path)
        metadata_rows.append({
            "file": f"audio/{filename}",
            "language": language
        })
        
        stats[language] += 1
    
    # Create metadata CSV
    metadata_file = OUTPUT_DIR / "metadata.csv"
    fieldnames = ["file", "language"]
    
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