"""Placeholder for W-PVLMedSeg data preprocessing and dataset loaders.

Release Status Notice (Ongoing Journal Extension):
This work is currently undergoing further refinement and extension for an
upcoming journal submission. Therefore, part of the experimental pipeline—
specifically the modality-aware data preprocessing, augmentation, and dataset
loading routines, together with `train.py` and `test.py`—is temporarily not
provided in this public release.

Available components in this repository:
  - Core model architecture and VLM/PVL modules: `trainers/`
  - Per-dataset configurations across all 16 benchmarks: `configs/`
  - Exact train/validation/test splits and text prompt tables: `data_splits/`
  - Metric computation and complexity/latency profiling: `utils/`

The complete data preprocessing and dataset loading pipeline will be released
following completion of the extended journal work.
"""

from __future__ import annotations

import sys

RELEASE_NOTICE = (
    "[W-PVLMedSeg Release Notice] This work is being further refined and extended "
    "for an upcoming journal submission; therefore, part of the pipeline "
    "(data preprocessing in `datasets/dataloader.py` and training/evaluation in "
    "`train.py` / `test.py`) is temporarily not provided. Please see `trainers/`, "
    "`configs/`, and `data_splits/` for the released model architecture, "
    "configurations, and benchmark splits."
)


class RandomGenerator:
    """Placeholder for training-time preprocessing and augmentation."""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(RELEASE_NOTICE)


class ValGenerator:
    """Placeholder for validation/test-time deterministic preprocessing."""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(RELEASE_NOTICE)


class DatasetSegmentation:
    """Placeholder for multi-modality 2D medical image-prompt dataset loader."""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(RELEASE_NOTICE)


def main() -> int:
    print(RELEASE_NOTICE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
