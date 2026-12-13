"""Dataset loading and preprocessing package (placeholder).

Release Status Notice (Ongoing Journal Extension):
This work is currently being further refined and extended for an upcoming
journal submission. Consequently, parts of the end-to-end pipeline—including
the data preprocessing and dataset loading implementation in `datasets/` as
well as the training and evaluation scripts (`train.py` and `test.py`)—are
temporarily withheld and replaced with placeholders at this stage.

The core W-PVLMedSeg architecture (`trainers/`), full per-dataset YAML
configurations (`configs/`), exact train/validation/test split and prompt
tables (`data_splits/`), and evaluation/profiling utilities (`utils/`) are
publicly available in this repository.
"""

from .dataloader import DatasetSegmentation, RandomGenerator, ValGenerator

__all__ = [
    "DatasetSegmentation",
    "RandomGenerator",
    "ValGenerator",
]
