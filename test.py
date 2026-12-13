"""Placeholder for W-PVLMedSeg evaluation and inference entry point (`test.py`).

Release Status Notice (Ongoing Journal Extension):
This work is currently undergoing further refinement and extension for an
upcoming journal submission. Therefore, part of the experimental pipeline—
specifically the evaluation/inference script (`test.py`), training script
(`train.py`), and data preprocessing module (`datasets/dataloader.py`)—is
temporarily not provided in this public release.

Available components in this repository:
  - Core W-PVLMedSeg architecture and VLM/PVL modules: `trainers/`
  - Per-dataset YAML configurations across all 16 benchmarks: `configs/`
  - Exact train/validation/test splits and text prompt tables: `data_splits/`
  - Standalone DSC/NSD scoring and efficiency profiling: `utils/eval.py`,
    `utils/SurfaceDice.py`, and `utils/profile_efficiency.py`

The complete evaluation and inference pipeline will be released following
completion of the extended journal work.
"""

from __future__ import annotations

import sys

RELEASE_NOTICE = (
    "[W-PVLMedSeg Release Notice] This work is being further refined and extended "
    "for an upcoming journal submission; therefore, part of the pipeline "
    "(`test.py`, `train.py`, and data preprocessing in `datasets/dataloader.py`) "
    "is temporarily not provided. Core model modules (`trainers/`), per-dataset "
    "configurations (`configs/`), and benchmark splits (`data_splits/`) are "
    "available in this repository."
)


def evaluate(*args, **kwargs) -> None:
    """Placeholder evaluation entry function."""
    raise NotImplementedError(RELEASE_NOTICE)


def main() -> int:
    print(RELEASE_NOTICE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
