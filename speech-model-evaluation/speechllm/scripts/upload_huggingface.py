#!/usr/bin/env python3
"""
Upload audio dataset to HuggingFace using upload_large_folder.

Benefits:
- Built-in rate limiting and retry logic
- Resumable (can restart without re-uploading)
- Handles large number of files efficiently
- Creates commits in batches (multi-commit)
"""

import os
from pathlib import Path
from huggingface_hub import HfApi, create_repo


# Configuration
DATASET_DIR = Path("data_persona/crosslingual_asr_entity_bias_benchmark")
REPO_ID = "chaurAr/crosslingual-asr-entity-benchmark"
REPO_TYPE = "dataset"


def main():
    print("=" * 60)
    print("HuggingFace Large Folder Upload")
    print("=" * 60)

    # Check for HuggingFace token
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("Error: HF_TOKEN environment variable not set")
        print("Set it with: export HF_TOKEN=your_token")
        return

    api = HfApi(token=token)

    # Create repo if it doesn't exist
    print(f"\nCreating/checking repository: {REPO_ID}")
    create_repo(REPO_ID, repo_type=REPO_TYPE, token=token, exist_ok=True)
    print("Repository ready!")

    # Upload the entire dataset folder
    print(f"\nUploading folder: {DATASET_DIR}")
    print("This handles rate limiting, retries, and resumability automatically.")
    print("-" * 60)

    api.upload_large_folder(
        folder_path=str(DATASET_DIR),
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        allow_patterns=["*.csv", "*.wav"],
    )

    print("\n" + "=" * 60)
    print("Upload complete!")
    print(f"Dataset: https://huggingface.co/datasets/{REPO_ID}")
    print("=" * 60)


if __name__ == "__main__":
    main()