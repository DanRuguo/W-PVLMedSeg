"""Placeholder for W-PVLMedSeg training entry point (`train.py`).

Release Status Notice (Ongoing Journal Extension):
This work is currently undergoing further refinement and extension for an
upcoming journal submission. Therefore, part of the experimental pipeline—
specifically the training script (`train.py`), evaluation script (`test.py`),
and data preprocessing module (`datasets/dataloader.py`)—is temporarily not
provided in this public release.

Available components in this repository:
  - Core W-PVLMedSeg architecture and VLM/PVL modules: `trainers/`
  - Per-dataset YAML configurations across all 16 benchmarks: `configs/`
  - Exact train/validation/test splits and text prompt tables: `data_splits/`
  - Metric computation and parameter/FLOPs/latency profiling: `utils/`

The complete training pipeline will be released following completion of the
extended journal work.
"""

from __future__ import annotations

import sys

RELEASE_NOTICE = (
    "[W-PVLMedSeg Release Notice] This work is being further refined and extended "
    "for an upcoming journal submission; therefore, part of the pipeline "
    "(`train.py`, `test.py`, and data preprocessing in `datasets/dataloader.py`) "
    "is temporarily not provided. Core model modules (`trainers/`), per-dataset "
    "configurations (`configs/`), and benchmark splits (`data_splits/`) are "
    "available in this repository."
)


def train(*args, **kwargs) -> None:
    """Placeholder training entry function."""
    raise NotImplementedError(RELEASE_NOTICE)


def main() -> int:
    print(RELEASE_NOTICE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
