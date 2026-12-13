"""Placeholder for Pancreatic EUS dataset preprocessing (`preprocess_EUS.py`).

Upstream Attribution Notice:
The Pancreatic Endoscopic Ultrasound (EUS) raw image and annotation extraction
script originates from the MedCLIPSeg benchmark repository by Koleilat et al.
Rather than redistributing the upstream preprocessing script here, please
obtain the original EUS dataset preparation script directly from the official
MedCLIPSeg repository:

    https://github.com/HealthX-Lab/MedCLIPSeg

In addition, general modality-specific preprocessing routines for W-PVLMedSeg
are temporarily withheld while an extended journal version of this work is
under preparation.
"""

from __future__ import annotations

import sys

UPSTREAM_MEDCLIPSEG_URL = "https://github.com/HealthX-Lab/MedCLIPSeg"

NOTICE = (
    "[W-PVLMedSeg Attribution & Release Notice] The EUS dataset extraction script "
    "originates from the official MedCLIPSeg repository. Please refer directly to "
    f"the original authors' implementation at: {UPSTREAM_MEDCLIPSEG_URL}"
)


def main() -> int:
    print(NOTICE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
