"""
Upload fine-tuned BERTweet model to HuggingFace Hub
=====================================================
Run this ONCE from your local machine to push the model weights
to HuggingFace so they can be downloaded on deployment.

Prerequisites:
    pip install huggingface_hub
    huggingface-cli login          # paste your HF access token

Usage:
    python scripts/upload_model_to_hf.py

This creates a repo at:
    https://huggingface.co/<YOUR_HF_USERNAME>/bertweet-mental-health-ng
"""

import argparse
from pathlib import Path
from huggingface_hub import HfApi, create_repo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "bertweet_mental_health"

# Change this to your HuggingFace username
DEFAULT_REPO = "Tes-program/bertweet-mental-health-ng"


def main():
    parser = argparse.ArgumentParser(description="Upload model to HuggingFace Hub")
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"HuggingFace repo ID (default: {DEFAULT_REPO})",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make the repo private",
    )
    args = parser.parse_args()

    if not MODEL_DIR.exists():
        print(f"ERROR: Model directory not found: {MODEL_DIR}")
        return

    api = HfApi()

    # Create repo (no-op if it already exists)
    print(f"Creating repo: {args.repo} ...")
    create_repo(
        repo_id=args.repo,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )

    # Upload all model files
    print(f"Uploading model files from: {MODEL_DIR}")
    api.upload_folder(
        folder_path=str(MODEL_DIR),
        repo_id=args.repo,
        repo_type="model",
        commit_message="Upload fine-tuned BERTweet mental health model",
    )

    print(f"\nDone! Model available at: https://huggingface.co/{args.repo}")
    print(f"Use this repo ID in your .env:  HF_MODEL_REPO={args.repo}")


if __name__ == "__main__":
    main()
