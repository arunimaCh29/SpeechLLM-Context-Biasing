#!/usr/bin/env python3
"""
Script to extract statistics from evaluation result JSON files.
Extracts: folder name, file base_name, agg_wer, ne_exact_match_rate, ne_agg_char_er
from all files in stat/data_persona directory.
"""

import json
import os
from pathlib import Path


def extract_stats_from_file(filepath):
    """Extract required statistics from a single JSON file."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    folder = data.get('folder', '')
    results = []
    
    # Extract per-file statistics
    for file_entry in data.get('files', []):
        base_name = file_entry.get('base_name', '')
        stats = file_entry.get('statistics', {})
        
        results.append({
            'folder': folder,
            'base_name': base_name,
            'agg_wer': stats.get('agg_wer', ''),
            'ne_exact_match_rate': stats.get('ne_exact_match_rate', ''),
            'ne_agg_char_er': stats.get('ne_agg_char_er', ''),
            'type': 'file'
        })
    
    # Extract overall statistics
    overall = data.get('overall', {})
    overall_stats = overall.get('statistics', {})
    results.append({
        'folder': folder,
        'base_name': 'OVERALL',
        'agg_wer': overall_stats.get('agg_wer', ''),
        'ne_exact_match_rate': overall_stats.get('ne_exact_match_rate', ''),
        'ne_agg_char_er': overall_stats.get('ne_agg_char_er', ''),
        'type': 'overall'
    })
    
    return results


def main():
    stats_dir = Path('speech-model-evaluation/data_persona/stats/data_persona')
    
    # Get all JSON files in the directory
    json_files = sorted(stats_dir.glob('*'))
    
    all_results = []
    
    for json_file in json_files:
        if json_file.is_file():
            try:
                results = extract_stats_from_file(json_file)
                all_results.extend(results)
            except Exception as e:
                print(f"Error processing {json_file}: {e}")
    
    # Print as markdown table
    print("| Folder | Base Name | agg_wer | ne_exact_match_rate | ne_agg_char_er |")
    print("|--------|-----------|---------|---------------------|----------------|")
    
    for result in all_results:
        folder = result['folder'].replace('data_persona/', '')
        base_name = result['base_name']
        agg_wer = f"{result['agg_wer']:.4f}" if result['agg_wer'] else ''
        ne_exact_match_rate = f"{result['ne_exact_match_rate']:.4f}" if result['ne_exact_match_rate'] else ''
        ne_agg_char_er = f"{result['ne_agg_char_er']:.4f}" if result['ne_agg_char_er'] else ''
        
        print(f"| {folder} | {base_name} | {agg_wer} | {ne_exact_match_rate} | {ne_agg_char_er} |")


if __name__ == '__main__':
    main()