import argparse
import os
import shutil

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import HfHubHTTPError

DEFAULT_REPO_ID = os.environ.get("WPVLMEDSEG_MODEL_REPO_ID", "DanRuguo/W-PVLMedSeg")
DEFAULT_CKPT_NAME = "WPVLMedSeg_unimedclip_ViT-B-16_latest.pth"
RESTRICTED_NOTICE = (
    "[W-PVLMedSeg Notice] Hosted checkpoints on Hugging Face are currently set "
    "to private/restricted access while an extended journal version of this work "
    "is in preparation. Authorized collaborators may pass `--token` or set `HF_TOKEN`."
)


def main(args):
    dataset = args.dataset
    data_percentage = args.data_percentage
    seed = args.seed

    if data_percentage is None or data_percentage == 100:
        dataset_dir = dataset
        hf_subdir = dataset
    else:
        dataset_dir = f"{dataset}_{data_percentage}"
        hf_subdir = f"{dataset}_{data_percentage}"

    output_root = args.output_root.strip("/\\")
    target_dir = os.path.join(output_root, dataset_dir, "trained_models", f"seed{seed}")
    os.makedirs(target_dir, exist_ok=True)
    target_ckpt = os.path.join(target_dir, args.checkpoint_name)

    remote_output_root = output_root.replace("\\", "/")
    hf_path = f"{remote_output_root}/{hf_subdir}/trained_models/seed{seed}/{args.checkpoint_name}"

    if os.path.exists(target_ckpt):
        print(f"Found checkpoint: {target_ckpt}")
        return

    suffix = "" if data_percentage in [None, 100] else f" ({data_percentage}%)"
    print(f"Downloading W-PVLMedSeg checkpoint for {dataset}{suffix}")
    print(f"Source repo: {args.repo_id}")
    print(f"Remote path: {hf_path}")

    try:
        cached_file = hf_hub_download(
            repo_id=args.repo_id,
            repo_type="model",
            filename=hf_path,
            local_dir=None,
            local_dir_use_symlinks=False,
            token=args.token,
        )
    except HfHubHTTPError as exc:
        print(RESTRICTED_NOTICE)
        raise SystemExit(1) from exc

    shutil.copy(cached_file, target_ckpt)
    print(f"Checkpoint placed at: {target_ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data_percentage", type=int, default=None)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--output-root", default="outputs_wpvlmedseg_efficiency")
    parser.add_argument("--checkpoint-name", default=DEFAULT_CKPT_NAME)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    main(args)
