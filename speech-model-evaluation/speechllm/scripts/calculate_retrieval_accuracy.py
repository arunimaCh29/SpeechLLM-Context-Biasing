#!/usr/bin/env python3
"""
Script to calculate entity retrieval accuracy.

This script:
1. Reads the retrieval_log.jsonl file to get retrieved entities for each sample_id
2. Reads the data jsonl files to get the  actual named entity for each sample_id
3. Calculates what percentage of sample_ids had the original named entity in the list of retrieved_entities
4. Draws a curve of the entities that were correct with the similarity score
5. Plots ROC curve for finding the best similarity score threshold
"""

import argparse
import json
import os
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc


def load_retrieval_log(retrieval_log_path: str) -> Dict[str, dict]:
    """Load retrieval log and index by sample_id."""
    retrieval_data = {}
    with open(retrieval_log_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                sample_id = entry['sample_id']
                retrieval_data[sample_id] = entry
    return retrieval_data


def load_data_persona_entities(data_persona_dir: str) -> Dict[str, dict]:
    """Load all data_persona jsonl files and index by sample_id."""
    entity_data = {}
    
    # Find all jsonl files in the generated directory
    jsonl_files = glob.glob(os.path.join(data_persona_dir, "*.jsonl"))
    
    for jsonl_file in jsonl_files:
        print(f"Loading: {jsonl_file}")
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    sample_id = entry['sample_id']
                    entity_data[sample_id] = {
                        'named_entity': entry.get('named_entity', ''),
                        'entity_category': entry.get('entity_category', ''),
                        'text': entry.get('text', ''),
                        'language_1': entry.get('language_1', ''),
                        'language_2': entry.get('language_2', ''),
                        # Groups rows that share one underlying utterance (a
                        # multi-entity sentence has one row per gold entity, all
                        # with the same audio path and hence the same retrieval).
                        'audio_group': entry.get('full_text_audio_path') or sample_id,
                    }
    
    print(f"Loaded {len(entity_data)} entities from data_persona")
    return entity_data


def normalize_entity_name(name: str) -> str:
    """Normalize entity name for comparison."""
    # Convert to lowercase and strip whitespace
    normalized = name.lower().strip()
    # Remove extra whitespace
    normalized = ' '.join(normalized.split())
    return normalized


def check_entity_in_retrieved(
    actual_entity: str, 
    retrieved_entities: List[dict]
) -> Tuple[bool, Optional[float]]:
    """
    Check if the actual entity is in the list of retrieved entities.
    Returns (is_found, similarity_score) tuple.
    """
    normalized_actual = normalize_entity_name(actual_entity)
    
    for retrieved in retrieved_entities:
        retrieved_name = normalize_entity_name(retrieved.get('name', ''))
        
        # Check for exact match
        if normalized_actual == retrieved_name:
            return True, retrieved.get('similarity_score', 0.0)
        
        # Check if one is contained in the other (partial match)
        if normalized_actual in retrieved_name or retrieved_name in normalized_actual:
            return True, retrieved.get('similarity_score', 0.0)
    
    return False, None


def calculate_accuracy(
    retrieval_data: Dict[str, dict],
    entity_data: Dict[str, dict]
) -> Dict:
    """Calculate retrieval accuracy metrics."""
    total_samples = 0
    correct_retrievals = 0
    correct_with_scores = []  # List of (sample_id, similarity_score)
    incorrect_samples = []
    all_scores = []  # List of (is_correct, similarity_score) for ROC curve
    
    for sample_id, retrieval_entry in retrieval_data.items():
        total_samples += 1
        
        # Get actual entity from data_persona
        if sample_id not in entity_data:
            print(f"Warning: Sample {sample_id} not found in data_persona")
            continue
        
        actual_entity = entity_data[sample_id]['named_entity']
        retrieved_entities = retrieval_entry.get('retrieved_entities', [])
        
        is_found, similarity_score = check_entity_in_retrieved(
            actual_entity,
            retrieved_entities
        )
        
        # Get the top similarity score for this sample (for ROC curve)
        top_score = retrieved_entities[0].get('similarity_score', 0.0) if retrieved_entities else 0.0
        all_scores.append((1 if is_found else 0, top_score))
        
        if is_found:
            correct_retrievals += 1
            correct_with_scores.append((sample_id, similarity_score))
        else:
            incorrect_samples.append({
                'sample_id': sample_id,
                'actual_entity': actual_entity,
                'retrieved_entities': [e.get('name') for e in retrieved_entities[:5]]  # Top 5
            })
    
    accuracy = (correct_retrievals / total_samples * 100) if total_samples > 0 else 0
    
    return {
        'total_samples': total_samples,
        'correct_retrievals': correct_retrievals,
        'incorrect_retrievals': total_samples - correct_retrievals,
        'accuracy_percentage': accuracy,
        'correct_with_scores': correct_with_scores,
        'incorrect_samples': incorrect_samples,
        'all_scores': all_scores  # For ROC curve: (label, score)
    }


def calculate_audio_level_accuracy(
    retrieval_data: Dict[str, dict],
    entity_data: Dict[str, dict]
) -> Dict:
    """Score per underlying utterance instead of per gold entity: an audio counts
    as correct if ANY of its gold entities is in the (shared) retrieved list.

    A multi-entity sentence contributes one row per gold entity, all sharing the
    same retrieval (see entity_data's 'audio_group'). This view isolates whether
    retrieval works on the utterance at all, independent of the projection heads
    never having been trained on more than one entity per sentence, so a low
    entity-level score cannot be blamed on real-speech transfer alone. It is
    strictly looser than entity-level accuracy (calculate_accuracy) and does not
    imply every entity in a multi-entity sentence would be biased correctly.
    """
    audio_hits: Dict[str, bool] = {}
    audio_entities: Dict[str, list] = {}

    for sample_id, retrieval_entry in retrieval_data.items():
        if sample_id not in entity_data:
            continue
        info = entity_data[sample_id]
        audio_key = info['audio_group']
        actual_entity = info['named_entity']
        retrieved_entities = retrieval_entry.get('retrieved_entities', [])
        is_found, _ = check_entity_in_retrieved(actual_entity, retrieved_entities)
        audio_hits[audio_key] = audio_hits.get(audio_key, False) or is_found
        audio_entities.setdefault(audio_key, []).append(actual_entity)

    total_audios = len(audio_hits)
    correct_audios = sum(1 for hit in audio_hits.values() if hit)
    accuracy = (correct_audios / total_audios * 100) if total_audios > 0 else 0

    return {
        'total_audios': total_audios,
        'correct_audios': correct_audios,
        'incorrect_audios': total_audios - correct_audios,
        'audio_level_accuracy_percentage': accuracy,
    }


def draw_similarity_curve(
    correct_with_scores: List[Tuple[str, float]], 
    output_path: str,
    title: str = "Entity Retrieval Accuracy Curve"
):
    """Draw a curve of correct entities with their similarity scores."""
    if not correct_with_scores:
        print("No correct retrievals to plot")
        return
    
    # Sort by similarity score
    sorted_scores = sorted(correct_with_scores, key=lambda x: x[1], reverse=True)
    scores = [s[1] for s in sorted_scores]
    sample_ids = [s[0] for s in sorted_scores]
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Line curve of similarity scores
    ax1 = axes[0]
    x_positions = range(len(scores))
    ax1.plot(x_positions, scores, 'b-', linewidth=2, marker='o', markersize=3)
    ax1.fill_between(x_positions, scores, alpha=0.3)
    ax1.set_xlabel('Rank (sorted by similarity score)', fontsize=12)
    ax1.set_ylabel('Similarity Score', fontsize=12)
    ax1.set_title('Similarity Scores of Correctly Retrieved Entities', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.0])
    
    # Add statistics annotation
    mean_score = np.mean(scores)
    median_score = np.median(scores)
    ax1.axhline(y=mean_score, color='r', linestyle='--', label=f'Mean: {mean_score:.3f}')
    ax1.axhline(y=median_score, color='g', linestyle='--', label=f'Median: {median_score:.3f}')
    ax1.legend()
    
    # Plot 2: Histogram of similarity scores
    ax2 = axes[1]
    ax2.hist(scores, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    ax2.set_xlabel('Similarity Score', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Distribution of Similarity Scores for Correct Retrievals', fontsize=14)
    ax2.grid(True, alpha=0.3)
    
    # Add mean line
    ax2.axvline(x=mean_score, color='r', linestyle='--', linewidth=2, label=f'Mean: {mean_score:.3f}')
    ax2.legend()
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Curve saved to: {output_path}")
    
    return {
        'mean_score': mean_score,
        'median_score': median_score,
        'min_score': min(scores),
        'max_score': max(scores),
        'std_score': np.std(scores)
    }


def plot_roc_curve(
    all_scores: List[Tuple[int, float]],
    output_path: str,
    title: str = "ROC Curve for Entity Retrieval"
) -> Dict:
    """Plot ROC curve to find the best similarity score threshold."""
    if not all_scores:
        print("No scores to plot")
        return {}
    
    # Extract labels and scores
    labels = np.array([s[0] for s in all_scores])
    scores = np.array([s[1] for s in all_scores])
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    
    # Find optimal threshold (Youden's J statistic)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[optimal_idx]
    optimal_tpr = tpr[optimal_idx]
    optimal_fpr = fpr[optimal_idx]
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: ROC Curve
    ax1 = axes[0]
    ax1.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax1.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random classifier')
    ax1.scatter([optimal_fpr], [optimal_tpr], color='red', s=100, zorder=5,
                label=f'Optimal threshold = {optimal_threshold:.3f}')
    ax1.set_xlabel('False Positive Rate', fontsize=12)
    ax1.set_ylabel('True Positive Rate', fontsize=12)
    ax1.set_title('ROC Curve for Entity Retrieval', fontsize=14)
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])
    
    # Plot 2: TPR and FPR vs Threshold
    ax2 = axes[1]
    ax2.plot(thresholds, tpr, 'b-', linewidth=2, label='True Positive Rate (TPR)')
    ax2.plot(thresholds, fpr, 'r-', linewidth=2, label='False Positive Rate (FPR)')
    ax2.plot(thresholds, j_scores, 'g-', linewidth=2, label="Youden's J (TPR - FPR)")
    ax2.axvline(x=optimal_threshold, color='red', linestyle='--', linewidth=1.5,
                label=f'Optimal threshold = {optimal_threshold:.3f}')
    ax2.set_xlabel('Similarity Score Threshold', fontsize=12)
    ax2.set_ylabel('Rate', fontsize=12)
    ax2.set_title('TPR/FPR vs Similarity Score Threshold', fontsize=14)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, 1])
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"ROC curve saved to: {output_path}")
    
    return {
        'auc': roc_auc,
        'optimal_threshold': optimal_threshold,
        'optimal_tpr': optimal_tpr,
        'optimal_fpr': optimal_fpr,
        'fpr': fpr,
        'tpr': tpr,
        'thresholds': thresholds
    }


def main():
    ap = argparse.ArgumentParser(description="Entity retrieval accuracy from retrieval logs")
    ap.add_argument("--retrieval-log-dir",
                    default="/home/vscode/speech-data-gen/data/split/bias_experiment_multilingual_full_mono_bug/",
                    help="Directory with retrieval_log_*.jsonl files")
    ap.add_argument("--test-input", default="/home/vscode/speech-data-gen/data/split/test",
                    help="Directory with test JSONL files holding the gold entities")
    ap.add_argument("--output-dir",
                    default="/home/vscode/speech-data-gen/evaluation_bias_experiment_test_split_mono_bug")
    # Audio-level (at-least-one-entity-per-audio) scoring is MSNER-only: the heads
    # are never trained on multi-entity sentences, so this isolates real-speech
    # transfer from that untrained capability. Other eval sets are single-entity
    # by construction, so entity-level accuracy already IS audio-level there.
    ap.add_argument("--msner", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    retrieval_log_dir = args.retrieval_log_dir
    data_persona_dir = args.test_input
    output_dir = args.output_dir
    msner = args.msner
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nLoading data entities from: {data_persona_dir}")
    entity_data = load_data_persona_entities(data_persona_dir)
    
    print("=" * 60)
    print("Entity Retrieval Accuracy Calculator")
    print("=" * 60)

    if not os.path.exists(retrieval_log_dir):
        print('retrieval log path does not exist')
    
    for file in Path(retrieval_log_dir).glob('*.jsonl'):
        print(f"\nLoading retrieval log from: {file}")
        retrieval_data = load_retrieval_log(file)
        print(f"Loaded {len(retrieval_data)} retrieval entries")
    
        results = calculate_accuracy(retrieval_data, entity_data)

        print(f"Total samples: {results['total_samples']}")
        print(f"Correct retrievals: {results['correct_retrievals']}")
        print(f"Incorrect retrievals: {results['incorrect_retrievals']}")
        print(f"Accuracy (entity-level): {results['accuracy_percentage']:.2f}%")

        results_json = {
            'total_samples': results['total_samples'],
            'correct_retrievals': results['correct_retrievals'],
            'incorrect_retrievals': results['incorrect_retrievals'],
            'accuracy_percentage': results['accuracy_percentage'],
            'correct_with_scores': [[sid, score] for sid, score in results['correct_with_scores']],
            'incorrect_samples': results['incorrect_samples'],
        }

        if msner:
            audio_results = calculate_audio_level_accuracy(retrieval_data, entity_data)
            print(f"Total audios: {audio_results['total_audios']}")
            print(f"Accuracy (at least one entity per audio): "
                  f"{audio_results['audio_level_accuracy_percentage']:.2f}%")
            results_json.update({
                'total_audios': audio_results['total_audios'],
                'correct_audios': audio_results['correct_audios'],
                'incorrect_audios': audio_results['incorrect_audios'],
                'audio_level_accuracy_percentage': audio_results['audio_level_accuracy_percentage'],
            })

        file_name = Path(file).stem.split('_')[3]

        results_output_path = os.path.join(output_dir, f"retrieval_accuracy_results_overlap_{file_name}.json")
        with open(results_output_path, 'w') as f:
            # Convert tuples to lists for JSON serialization
            json.dump(results_json, f, indent=2)
        print(f"\nResults saved to: {results_output_path}")
        
        # Draw similarity curve
        curve_output_path = os.path.join(output_dir, f"retrieval_similarity_curve_overlap_{file_name}.png")
        stats = draw_similarity_curve(
            results['correct_with_scores'],
            curve_output_path,
            title=f"Entity Retrieval Accuracy: {results['accuracy_percentage']:.2f}%"
        )
        
        print("\n" + "=" * 60)
        print("SIMILARITY SCORE STATISTICS")
        print("=" * 60)
        print(f"Mean similarity score: {stats['mean_score']:.4f}")
        print(f"Median similarity score: {stats['median_score']:.4f}")
        print(f"Min similarity score: {stats['min_score']:.4f}")
        print(f"Max similarity score: {stats['max_score']:.4f}")
        print(f"Std deviation: {stats['std_score']:.4f}")
        
        # Plot ROC curve
        roc_output_path = os.path.join(output_dir, f"retrieval_roc_curve_overlap_{file_name}.png")
        roc_stats = plot_roc_curve(
            results['all_scores'],
            roc_output_path,
            title=f"ROC Curve - AUC: {results['accuracy_percentage']:.2f}%"
        )
        
        print("\n" + "=" * 60)
        print("ROC CURVE STATISTICS")
        print("=" * 60)
        print(f"AUC Score: {roc_stats['auc']:.4f}")
        print(f"Optimal threshold: {roc_stats['optimal_threshold']:.4f}")
        print(f"TPR at optimal threshold: {roc_stats['optimal_tpr']:.4f}")
        print(f"FPR at optimal threshold: {roc_stats['optimal_fpr']:.4f}")
        
        # Print some incorrect examples
        if results['incorrect_samples']:
            print("\n" + "=" * 60)
            print("SAMPLE INCORRECT RETRIEVALS (first 5)")
            print("=" * 60)
            for i, inc in enumerate(results['incorrect_samples'][:5]):
                print(f"\n{i+1}. Sample ID: {inc['sample_id']}")
                print(f"   Actual entity: {inc['actual_entity']}")
                print(f"   Top retrieved: {inc['retrieved_entities']}")


if __name__ == "__main__":
    main()