import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


DEFAULT_REPO_ID = os.environ.get("WPVLMEDSEG_MODEL_REPO_ID", "DanRuguo/W-PVLMedSeg")
DEFAULT_ALLOW_PATTERNS = [
    "checkpoints/*",
    "outputs_wpvlmedseg_efficiency/**/*.pth",
    "outputs_wpvlmedseg_efficiency/**/*.txt",
    "outputs_wpvlmedseg_efficiency/**/*.csv",
    "outputs_wpvlmedseg_ood/**/*.pth",
    "outputs_wpvlmedseg_ood/**/*.txt",
    "outputs_wpvlmedseg_ood/**/*.csv",
    "wpvlmedseg_hf_manifest.json",
]


def main(args):
    target_dir = Path(args.local_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading W-PVLMedSeg checkpoints from: {args.repo_id}")
    print(f"Target directory: {target_dir}")

    snapshot_download(
        repo_id=args.repo_id,
        repo_type="model",
        revision=args.revision,
        local_dir=str(target_dir),
        force_download=args.force_download,
        max_workers=args.max_workers,
        token=args.token,
        allow_patterns=args.allow_patterns,
    )

    print("Download completed.")
    print(f"Checkpoints saved under: {target_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download W-PVLMedSeg hosted checkpoints and logs into the local project."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--local-dir", default=".")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--force_download", action="store_true")
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--allow-patterns", nargs="+", default=DEFAULT_ALLOW_PATTERNS)

    main(parser.parse_args())
