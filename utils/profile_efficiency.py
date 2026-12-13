#!/usr/bin/env python3
import argparse
import json
import os
import platform
import socket
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

# Profiling must be fully offline on the remote server. The model builder can
# use Hugging Face/Transformers helpers internally, so set offline flags before
# importing project modules that may initialize those libraries.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.profiler import ProfilerActivity, profile

from trainers import (
    build_wpvlmedseg_biomedclip,
    build_wpvlmedseg_clip,
    build_wpvlmedseg_pubmedclip,
    build_wpvlmedseg_unimedclip,
)
from utils.main_utils import load_cfg_from_cfg_file


def cfg_get(cfg, path, default=None):
    cur = cfg
    for key in path.split("."):
        if cur is None:
            return default
        if hasattr(cur, key):
            cur = getattr(cur, key)
        elif isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur


def build_model(cfg):
    name = str(cfg.MODEL.CLIP_MODEL).lower()
    if name == "unimedclip":
        return build_wpvlmedseg_unimedclip(cfg)
    if name == "biomedclip":
        return build_wpvlmedseg_biomedclip(cfg)
    if name == "clip":
        return build_wpvlmedseg_clip(cfg)
    if name == "pubmedclip":
        return build_wpvlmedseg_pubmedclip(cfg)
    raise NotImplementedError(cfg.MODEL.CLIP_MODEL)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    by_module = {}
    for name, param in model.named_parameters():
        top = name.split(".", 1)[0]
        item = by_module.setdefault(top, {"total": 0, "trainable": 0})
        item["total"] += param.numel()
        if param.requires_grad:
            item["trainable"] += param.numel()
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "trainable_ratio": trainable / total if total else 0.0,
        "by_module": dict(sorted(by_module.items())),
    }


def human_count(n):
    n = float(n)
    if n >= 1e9:
        return f"{n / 1e9:.3f}B"
    if n >= 1e6:
        return f"{n / 1e6:.3f}M"
    if n >= 1e3:
        return f"{n / 1e3:.3f}K"
    return f"{n:.0f}"


def make_inputs(cfg, batch_size, prompt):
    device = torch.device(cfg.MODEL.DEVICE)
    size = int(cfg.DATASET.SIZE)
    images = torch.randn(batch_size, 3, size, size, device=device)
    texts = [prompt] * batch_size
    modality_name = str(cfg_get(cfg, "DATASET.MODALITY", cfg_get(cfg, "DATASET.NAME", "default")))
    modalities = [modality_name] * batch_size
    return images, texts, modalities


def forward_once(model, images, texts, modalities, num_samples):
    if getattr(model, "supports_modality_adapter", False):
        return model(image=images, text=texts, modality=modalities, num_samples=num_samples)
    return model(image=images, text=texts, num_samples=num_samples)


def sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_latency(model, images, texts, modalities, num_samples, warmup, repeats):
    device = images.device
    with torch.inference_mode():
        for _ in range(warmup):
            forward_once(model, images, texts, modalities, num_samples=num_samples)
        sync_if_cuda(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            samples_ms = []
            for _ in range(repeats):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                forward_once(model, images, texts, modalities, num_samples=num_samples)
                end.record()
                torch.cuda.synchronize(device)
                samples_ms.append(float(start.elapsed_time(end)))
            peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        else:
            peak_memory_mb = None
            samples_ms = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                forward_once(model, images, texts, modalities, num_samples=num_samples)
                samples_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = statistics.mean(samples_ms)
    median_ms = statistics.median(samples_ms)
    p95_ms = sorted(samples_ms)[max(0, int(round(0.95 * len(samples_ms))) - 1)]
    return {
        "num_samples": num_samples,
        "warmup": warmup,
        "repeats": repeats,
        "latency_ms_mean": mean_ms,
        "latency_ms_median": median_ms,
        "latency_ms_p95": p95_ms,
        "throughput_img_s": images.shape[0] * 1000.0 / mean_ms if mean_ms > 0 else None,
        "peak_memory_mb": peak_memory_mb,
        "raw_latency_ms": samples_ms,
    }


def measure_flops(model, images, texts, modalities, num_samples):
    device = images.device
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    sync_if_cuda(device)
    with torch.inference_mode():
        with profile(activities=activities, with_flops=True, record_shapes=False, profile_memory=False) as prof:
            forward_once(model, images, texts, modalities, num_samples=num_samples)
            sync_if_cuda(device)

    total_flops = 0
    covered_events = 0
    for event in prof.key_averages():
        flops = getattr(event, "flops", 0) or 0
        if flops:
            covered_events += 1
            total_flops += int(flops)
    return {
        "num_samples": num_samples,
        "flops": total_flops,
        "gflops": total_flops / 1e9 if total_flops else 0.0,
        "covered_events": covered_events,
        "note": "torch.profiler(with_flops=True); mainly counts supported convolution and matrix-multiplication operators.",
    }


def maybe_load_checkpoint(model, checkpoint_path, device):
    if not checkpoint_path:
        return {"loaded": False, "path": ""}
    path = Path(checkpoint_path)
    if not path.is_file():
        return {"loaded": False, "path": str(path), "warning": "checkpoint file not found"}
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    missing, unexpected = model.load_state_dict(state, strict=False)
    return {
        "loaded": True,
        "path": str(path),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }


def collect_environment(device):
    cuda_available = torch.cuda.is_available() and device.type == "cuda"
    info = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": cuda_available,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
    }
    if cuda_available:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(idx),
                "gpu_capability": ".".join(map(str, torch.cuda.get_device_capability(idx))),
                "gpu_total_memory_mb": torch.cuda.get_device_properties(idx).total_memory / (1024 ** 2),
            }
        )
    return info


def parse_args():
    parser = argparse.ArgumentParser(description="Profile W-PVLMedSeg parameters, FLOPs, and inference latency.")
    parser.add_argument("--config-file", "--config", dest="config_file", default="configs/BUSI.yaml")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--num-samples", nargs="+", type=int, default=[1, 30])
    parser.add_argument("--prompt", default="segment the target region in this medical image.")
    parser.add_argument("--json-out", default="outputs/profile_efficiency.json")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_cfg_from_cfg_file(args.config_file)
    use_cuda = str(args.device).startswith("cuda") and torch.cuda.is_available()
    cfg.MODEL.DEVICE = args.device if use_cuda else "cpu"
    device = torch.device(cfg.MODEL.DEVICE)

    torch.manual_seed(1614)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(1614)
        torch.backends.cudnn.benchmark = True

    model = build_model(cfg).to(device).eval()
    checkpoint_status = maybe_load_checkpoint(model, args.checkpoint, device)
    model.eval()

    params = count_parameters(model)
    images, texts, modalities = make_inputs(cfg, args.batch_size, args.prompt)

    flops = []
    latency = []
    for num_samples in args.num_samples:
        flops.append(measure_flops(model, images, texts, modalities, num_samples=num_samples))
        latency.append(measure_latency(model, images, texts, modalities, num_samples=num_samples, warmup=args.warmup, repeats=args.repeats))

    payload = {
        "environment": collect_environment(device),
        "config": {
            "config_file": args.config_file,
            "dataset": str(cfg_get(cfg, "DATASET.NAME", "")),
            "modality": str(cfg_get(cfg, "DATASET.MODALITY", "")),
            "clip_model": str(cfg.MODEL.CLIP_MODEL),
            "backbone": str(cfg.MODEL.BACKBONE),
            "decoder": str(cfg_get(cfg, "MODEL.DECODER.TYPE", "baseline")),
            "input_size": int(cfg.DATASET.SIZE),
            "batch_size": int(args.batch_size),
            "prompt": args.prompt,
        },
        "checkpoint": checkpoint_status,
        "parameters": params,
        "flops": flops,
        "latency": latency,
    }

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "json": args.json_out,
        "total_params": params["total"],
        "trainable_params": params["trainable"],
        "latency": [
            {
                "num_samples": item["num_samples"],
                "mean_ms": round(item["latency_ms_mean"], 3),
                "img_s": round(item["throughput_img_s"], 3),
            }
            for item in latency
        ],
        "gflops": [
            {"num_samples": item["num_samples"], "gflops": round(item["gflops"], 3)}
            for item in flops
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
