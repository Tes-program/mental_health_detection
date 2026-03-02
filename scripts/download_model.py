"""
Download Model Weights
========================
Downloads the fine-tuned BERTweet model from HuggingFace Hub
into ``models/bertweet_mental_health/``.

This runs automatically on deployment startup if the model
directory is missing. Can also be called manually:

    python -m scripts.download_model

Environment variables:
    HF_MODEL_REPO   — HuggingFace repo ID (default: Tes-program/bertweet-mental-health-ng)
    HF_TOKEN         — (optional) HuggingFace token for private repos
"""

import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "bertweet_mental_health"
DEFAULT_REPO = "Tes-program/bertweet-mental-health-ng"


def download_model(
    repo_id: str | None = None,
    target_dir: Path | None = None,
    force: bool = False,
) -> Path:
    """
    Download model from HuggingFace Hub.

    Parameters
    ----------
    repo_id : str
        HuggingFace repo ID. Reads from ``HF_MODEL_REPO`` env var if not given.
    target_dir : Path
        Local directory to save model to. Defaults to ``models/bertweet_mental_health/``.
    force : bool
        If True, re-download even if model already exists locally.

    Returns
    -------
    Path to the downloaded model directory.
    """
    from huggingface_hub import snapshot_download

    repo_id = repo_id or os.getenv("HF_MODEL_REPO", DEFAULT_REPO)
    target_dir = target_dir or MODEL_DIR
    token = os.getenv("HF_TOKEN", None)

    # Skip if model already exists
    safetensors = target_dir / "model.safetensors"
    config = target_dir / "config.json"
    if not force and safetensors.exists() and config.exists():
        logger.info("Model already exists at %s — skipping download.", target_dir)
        return target_dir

    logger.info("Downloading model from HuggingFace: %s ...", repo_id)

    downloaded_path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        token=token,
        # Only download essential files
        allow_patterns=[
            "*.json",
            "*.txt",
            "*.safetensors",
            "*.codes",       # BPE codes for BERTweet tokenizer
        ],
    )

    logger.info("Model downloaded to: %s", downloaded_path)
    return Path(downloaded_path)


def ensure_model_exists() -> Path:
    """
    Check if model exists locally; download if not.
    This is the main entry point called during app startup.
    """
    if (MODEL_DIR / "model.safetensors").exists() and (MODEL_DIR / "config.json").exists():
        logger.info("Model found locally at %s", MODEL_DIR)
        return MODEL_DIR

    logger.info("Model not found locally — downloading from HuggingFace ...")
    return download_model()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download model from HuggingFace Hub")
    parser.add_argument("--repo", default=None, help="HuggingFace repo ID")
    parser.add_argument("--force", action="store_true", help="Force re-download")
    args = parser.parse_args()

    path = download_model(repo_id=args.repo, force=args.force)
    print(f"Model ready at: {path}")
