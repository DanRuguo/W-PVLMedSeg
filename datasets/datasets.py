"""Placeholder for W-PVLMedSeg data preprocessing (`datasets/datasets.py`).

Release Status Notice (Ongoing Journal Extension):
This work is currently undergoing further refinement and extension for an
upcoming journal submission. Therefore, part of the experimental pipeline—
specifically the modality-aware data preprocessing, augmentation, and dataset
loading routines (`datasets/datasets.py`, `datasets/dataloader.py`), together
with `train.py` and `test.py`—is temporarily not provided in this public
release.

Please see `trainers/` for the complete W-PVLMedSeg model architecture,
`configs/` for all 16 per-dataset YAML configurations, and `data_splits/` for
the exact train/validation/test split and prompt tables.
"""

from __future__ import annotations

import sys

try:
    from .dataloader import (
        RELEASE_NOTICE,
        DatasetSegmentation,
        RandomGenerator,
        ValGenerator,
    )
except ImportError:
    from dataloader import (  # type: ignore[no-redef]
        RELEASE_NOTICE,
        DatasetSegmentation,
        RandomGenerator,
        ValGenerator,
    )

__all__ = [
    "RELEASE_NOTICE",
    "DatasetSegmentation",
    "RandomGenerator",
    "ValGenerator",
]


def main() -> int:
    print(RELEASE_NOTICE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
