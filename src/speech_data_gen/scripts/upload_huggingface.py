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
DATASET_DIR = Path("data/audio_sampled_5k")
REPO_ID = "chaurAr/Cross-lingual-entity-dataset"
REPO_TYPE = "dataset"

NUM_WORKERS = int(os.environ.get("HF_UPLOAD_WORKERS", "4"))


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
    print(f"Workers: {NUM_WORKERS}")
    print("-" * 60)

    api.upload_large_folder(
        folder_path=str(DATASET_DIR),
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        allow_patterns=["*.wav", "*.csv"],
        num_workers=NUM_WORKERS,
        print_report=True,
    )

    print("\n" + "=" * 60)
    print("Upload complete!")
    print(f"Dataset: https://huggingface.co/datasets/{REPO_ID}")
    print("=" * 60)


if __name__ == "__main__":
    main()
