<div align="center">

# W-PVLMedSeg: Prompt-Guided Local-Global Decoding for Data-Efficient and Generalizable Medical Image Segmentation

**Accepted at AAAI 2027**

[![Conference](https://img.shields.io/badge/AAAI-2027-1f4e79.svg)](https://aaai.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoints-Restricted%20(Journal%20Extension)-ffd21e.svg)](#pretrained-backbones--trained-checkpoints)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f.svg)](LICENSE)

</div>

> [!NOTE]
> **Release Status (Ongoing Journal Extension):** This repository publicly releases the complete **W-PVLMedSeg** model architecture (`trainers/`), VLM backbone integrations (`biomedclip/`, `clip/`, `open_clip_lib/`), all 16 per-dataset YAML configurations (`configs/`), exact train/validation/test split and prompt tables (`data_splits/`), and evaluation/profiling utilities (`utils/SurfaceDice.py`, `utils/eval.py`, `utils/profile_efficiency.py`) under the [Apache License 2.0](LICENSE). Because this work is currently being further refined and extended for an upcoming journal submission, part of the experimental pipeline—specifically the data preprocessing module (`datasets/`) and the training/evaluation entry points (`train.py`, `test.py`)—is temporarily provided as placeholders, and full trained checkpoints on Hugging Face are set to restricted access until the journal extension is finalized.

---

## Overview

Text-guided medical image segmentation must translate vision-language semantics into spatially precise pixel masks, yet coarse patch tokens ($16 \times 16$) from pretrained medical vision-language models (VLMs) often blur ambiguous boundaries and miss tiny lesions. Built on a frozen **UniMedCLIP** scaffold with trainable probabilistic vision-language (**PVL**) adapters, **W-PVLMedSeg** restructures downstream dense reconstruction through two coupled architectural designs:

1. **Prompt-Conditioned Local-Global Evidence Organization:** A high-resolution local CNN stream and a multilevel global ViT feature pyramid remain strictly separate until four scale-aligned, text-conditioned bridges fuse boundary detail with prompt-aligned global context across $56 \times 56$ to $7 \times 7$ resolutions.
2. **Iterative, Semantically Anchored Dense Reconstruction:** A two-pass **W-shaped decoder** forms a multiscale hypothesis in Pass 1 and refines it in Pass 2 via scale-wise first-pass memory $[f_i, d_i]$ and a direct coarse semantic re-anchor $[d_4, f_4]$, paired with a **hybrid CLIP/W-PVL projection** that preserves the pretrained image-text alignment anchor.

<p align="center">
  <img src="assets/WPVLMedSeg_Overview.png" width="98%" alt="W-PVLMedSeg Architecture Overview" />
</p>

<p align="center">
  <img src="assets/WPVLMedSeg_Projection.png" width="94%" alt="Hybrid CLIP/W-PVL Projection" />
</p>

---

## Key Results

### 1. Multi-Modality Data Efficiency (Descriptive-Prompt Benchmark, 3-Seed Mean ± SD)

| Dataset | 10% DSC | 10% NSD | 25% DSC | 25% NSD | 50% DSC | 50% NSD | 100% DSC | 100% NSD |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Covid19** (CXR) | 80.64±0.08 | 86.69±0.13 | 82.80±0.07 | 88.60±0.08 | 83.37±0.08 | 89.20±0.15 | **84.34**±0.10 | **90.01**±0.13 |
| **EUS** (Pancreatic US) | 91.96±0.20 | 92.69±0.20 | 92.46±0.04 | 93.20±0.06 | **92.68**±0.03 | **93.41**±0.06 | 92.52±0.18 | 93.26±0.18 |
| **BUSI** (Breast US) | 72.86±0.42 | 75.26±0.46 | 82.34±0.90 | 84.71±0.91 | 82.94±0.68 | 85.21±0.71 | **86.19**±0.24 | **88.55**±0.27 |
| **BTMRI** (Brain MRI) | 83.68±0.38 | 86.88±0.69 | 86.94±0.11 | 90.28±0.18 | 88.69±0.17 | 92.00±0.23 | **90.30**±0.08 | **93.71**±0.16 |
| **Kvasir** (Endoscopy) | 83.15±0.44 | 85.21±0.45 | 87.59±0.63 | 89.58±0.72 | 90.36±0.44 | 92.26±0.46 | **90.89**±0.19 | **92.72**±0.18 |
| **ISIC** (Dermoscopy) | 90.93±0.07 | 91.89±0.08 | 91.75±0.17 | 92.70±0.18 | 92.54±0.05 | 93.48±0.12 | **92.70**±0.02 | **93.65**±0.02 |
| **Six-Modality Mean** | **83.87** | **86.44** | **87.31** | **89.84** | **88.43** | **90.93** | **89.49** | **91.98** |

### 2. Same-Task Cross-Dataset Transfer (4 Source + 10 Unseen OOD Datasets)

| Method | Provenance | All 14 Datasets DSC | All 14 Datasets NSD | 10 OOD Datasets DSC | 10 OOD Datasets NSD |
|:---|:---|---:|---:|---:|---:|
| MedCLIPSeg | Published | 81.90 | -- | 79.02 | -- |
| CAT-Seg | Published | 77.86 | -- | 74.57 | -- |
| VLSM-Adapter | Published | 76.85 | -- | 73.28 | -- |
| ProLearn | Local reproduction | 81.45 | 84.71 | 78.80 | 82.40 |
| FMISeg | Local reproduction | 80.07 | 83.01 | 76.91 | 79.53 |
| STPNet | Local reproduction | 79.02 | 83.79 | 75.60 | 81.34 |
| MTGT | Local reproduction | 76.42 | 77.98 | 72.34 | 74.06 |
| **W-PVLMedSeg** | **Ours (3 seeds)** | **83.46** | **86.45** | **80.87** | **84.21** |

### 3. Controlled Mask-Free Fixed-Prompt & Capacity-Matched Ablations (BUSI 25%)

Under a constant mask-free prompt (*"segment the target region in this medical image."*), source-validation-best checkpoint selection, fixed threshold `0.5`, and no TTA or post-processing:
- **Single-sample efficiency ($K=1$):** Outperforms retrained MedCLIPSeg by **+4.61 DSC / +4.52 NSD** (`75.67%` vs. `71.06%` DSC) at `62.8 ms/image`.
- **Capacity & FLOPs-matched control:** Surpasses a single-pass decoder matched within `<1%` in output-connected decoder/bridge parameters (`14.50M` vs. `14.58M`) and decoder FLOPs (`5.73G` vs. `5.78G`) by **+1.93 DSC / +1.92 NSD**.
- **Source-selected OOD transfer:** Achieves a **+1.79 DSC / +1.61 NSD** macro gain across four external breast ultrasound targets (`BUSBRA`, `BUSUC`, `BUID`, `UDIAT`), outperforming retrained MedCLIPSeg on every target in every seed.

<p align="center">
  <img src="assets/WPVLMedSeg_Seg.png" width="98%" alt="Qualitative Segmentation and Uncertainty Maps" />
</p>

---

## Repository Structure

```text
W-PVLMedSeg/
├── train.py                         # Training entry point (placeholder during journal extension)
├── test.py                          # Evaluation entry point (placeholder during journal extension)
├── requirements.txt                 # Python dependencies
├── LICENSE                          # Apache License 2.0
├── THIRD_PARTY_LICENSES.md          # Third-party open-source, VLM backbone, & dataset notices
├── configs/                         # Per-dataset YAML configurations (16 datasets)
├── data_splits/                     # Exact train/val/test split & prompt tables (*.xlsx)
├── datasets/                        # Data preprocessing placeholders & prompt token utilities
├── trainers/                        # W-PVLMedSeg architecture & VLM backbones (full source)
│   ├── local_cnn_encoder.py         # High-resolution local CNN stream
│   ├── global_pyramid_builder.py    # Multilevel global ViT feature pyramid
│   ├── w_pvl_sr_decoder.py          # Text-conditioned bridges & two-pass W-decoder
│   └── wpvlmedseg_unimedclip.py     # Main UniMedCLIP + PVL + W-decoder integration
├── scripts/                         # Batch command templates for efficiency, OOD, & ablations
├── utils/                           # DSC/NSD metrics, complexity/latency profiling & helpers
├── biomedclip/ clip/ open_clip_lib/ # Vision-language backbone modules
├── comparison_with_sota_methods/    # Official upstream baseline links & reproduction protocol
└── assets/                          # Architecture diagrams & dataset/usage documentation
```

---

## Installation

We recommend **Python 3.10** and **PyTorch 2.4+** with CUDA support:

```bash
git clone https://github.com/DanRuguo/W-PVLMedSeg.git
cd W-PVLMedSeg

conda create -n wpvlmedseg python=3.10 -y
conda activate wpvlmedseg

# Install a CUDA-compatible PyTorch build matching your driver
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

---

## Dataset Preparation

To respect patient data governance and upstream redistribution policies, **raw medical images are not redistributed** in this repository. Instead:

1. **Exact Splits & Text Prompts Included:** All 16 datasets' train/validation/test filename split tables (`10%`, `25%`, `50%`, `100%`) and text prompt annotations (`original` plus perturbation sets, following the [MedCLIPSeg](https://github.com/HealthX-Lab/MedCLIPSeg) Apache-2.0 benchmark split release) are included directly under [`data_splits/`](data_splits/).
2. **Download Official Images:** Obtain the raw images and ground-truth masks from each dataset's official upstream release listed in [`assets/DATASETS.md`](assets/DATASETS.md) (respecting each dataset's original license and data use agreement).
3. **Initialize `data/` Layout:** Copy the split tables into `data/` and organize the downloaded images and binary masks according to the filenames in `Prompts_Folder/*.xlsx`:

```bash
mkdir -p data
cp -r data_splits/* data/
```

The resulting `data/` directory matches the standard layout expected by all `configs/*.yaml` files:

```text
data/<DATASET>/
├── Prompts_Folder/       # Train_text*.xlsx, Val_text*.xlsx, Test_text_*.xlsx (from data_splits/)
├── Train_Folder/         # img/ and label/
├── Val_Folder/           # img/ and label/
└── Test_Folder/          # img/ and label/
```

See [`assets/DATASETS.md`](assets/DATASETS.md) for dataset split statistics, official upstream download references, and dataset preparation details.

---

## Pretrained Backbones & Trained Checkpoints

- **Frozen VLM Backbone (`UniMedCLIP`):** Obtain the upstream `unimed_clip_vit_b16.pt` (`ViT-B-16-quickgelu` with `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`) from the official [UniMed-CLIP repository](https://github.com/muzairkhattak/UniMed-CLIP) and place it under `checkpoints/`.
- **Trained W-PVLMedSeg Checkpoints:** Because an extended journal version of this work is currently in preparation with ongoing pipeline refinements, our Hugging Face checkpoint archive (`DanRuguo/W-PVLMedSeg`) is temporarily set to **private/restricted access**. Full trained checkpoints will be opened upon completion of the journal extension.

---

## Model Profiling & Pipeline Interface

> **Note:** As noted above, `datasets/dataloader.py`, `datasets/datasets.py`, `train.py`, and `test.py` are currently placeholders while the extended journal version is under active development. Model instantiation, parameter/FLOPs accounting, synchronized GPU latency profiling, and standalone mask metric scoring remain directly runnable:

```bash
# Parameter, FLOPs, and synchronized GPU latency profiling (K=1 and K=30)
python utils/profile_efficiency.py --config configs/BUSI.yaml --device cuda

# Standalone DSC and 2-pixel NSD scoring on saved binary masks
python utils/eval.py --config-file configs/BUSI.yaml --output-dir outputs_wpvlmedseg_efficiency --seed 1614
```

For reference on command-line conventions across data-efficiency, cross-dataset transfer, and ablation experiments, see [`assets/RUN.md`](assets/RUN.md) and [`scripts/`](scripts/). For official upstream links and the shared evaluation protocol of locally reproduced SOTA baselines (`ProLearn`, `FMISeg`, `STPNet`, `MTGT`), see [`comparison_with_sota_methods/README.md`](comparison_with_sota_methods/README.md).

---

## License & Third-Party Notices

- **Original W-PVLMedSeg Code:** All original **W-PVLMedSeg** modules (`trainers/local_cnn_encoder.py`, `trainers/global_pyramid_builder.py`, `trainers/w_pvl_decoder.py`, `trainers/w_pvl_sr_decoder.py`, model integration logic, YAML configurations, and original utilities) are released under the [Apache License 2.0](LICENSE).
- **Third-Party Code, Pretrained VLM Backbones & Datasets:** Bundled third-party modules (`MedCLIPSeg`, `CLIP`, `OpenCLIP`, `UniMed-CLIP` HF text-encoder wrapper, `timm`, Hugging Face `transformers`, `ScaleBlock`, and `SurfaceDice`), external pretrained VLM backbone checkpoints (`UniMed-CLIP` under **CC BY-NC 4.0**, `BiomedCLIP` and `PubMedCLIP` under **MIT**), and public medical imaging benchmarks remain governed by their respective upstream licenses and data use agreements. In particular, note that upstream `UniMed-CLIP` components and pretrained weights (`unimed_clip_vit_b16.pt`) are restricted to **non-commercial research and educational use (`CC BY-NC 4.0`)**; commercial deployments should substitute MIT/Apache-licensed backbones or obtain upstream authorization. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for full copyright notices and license texts.

---

## Acknowledgements

This codebase builds upon open-source software and benchmark split definitions from [MedCLIPSeg](https://github.com/HealthX-Lab/MedCLIPSeg) (Apache-2.0), [OpenCLIP](https://github.com/mlfoundations/open_clip) / [CLIP](https://github.com/openai/CLIP) (MIT), [timm](https://github.com/huggingface/pytorch-image-models) and [Hugging Face Transformers](https://github.com/huggingface/transformers) (Apache-2.0), and interfaces with [UniMed-CLIP](https://github.com/muzairkhattak/UniMed-CLIP) (CC BY-NC 4.0). We thank the original authors for releasing their open-source tools, pretrained models, and public benchmark protocols.

---

## Citation

If you find **W-PVLMedSeg** useful in your research, please cite our AAAI 2027 paper:

```bibtex
@inproceedings{feng2027wpvlmedseg,
  title     = {{W-PVLMedSeg}: Prompt-Guided Local-Global Decoding for Data-Efficient and Generalizable Medical Image Segmentation},
  author    = {Feng, Chuanzhe and Zhao, Haoyu and Xue, Kuijin and Zhang, Tianyu and Gong, Wenjuan and Alvarez, Jose M.},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```
