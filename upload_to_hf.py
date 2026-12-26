"""Upload a trained LoRA adapter directory + MODEL_CARD.md to HuggingFace Hub."""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", required=True, help="Local adapter directory (adapter_model.safetensors, adapter_config.json)")
    ap.add_argument("--repo-id", default="Apartman36/qwen35-4b-agro-route-lora")
    ap.add_argument("--model-card", default="MODEL_CARD.md")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = ap.parse_args()

    from huggingface_hub import HfApi

    adapter_dir = Path(args.adapter_dir)
    if not (adapter_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {adapter_dir}")

    card_src = Path(args.model_card)
    if card_src.exists():
        shutil.copy2(card_src, adapter_dir / "README.md")

    api = HfApi(token=args.token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload Qwen3.5-4B BF16 CE-LoRA adapter and Model Card",
    )
    print(f"Uploaded successfully: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
