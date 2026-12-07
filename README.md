---
license: apache-2.0
language:
- en
library_name: pytorch
pipeline_tag: image-segmentation
tags:
- aaai-2027
- aaai2027
- medical-image-segmentation
- vision-language
- clip
- pytorch
- wpvlmedseg
---

<div align="center">

# W-PVLMedSeg: Prompt-Guided Local-Global Decoding for Data-Efficient and Generalizable Medical Image Segmentation

**Accepted at AAAI 2027**

[![Conference](https://img.shields.io/badge/AAAI-2027-1f4e79.svg)](https://aaai.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-ffd21e.svg)](https://huggingface.co/DanRuguo/W-PVLMedSeg)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f.svg)](LICENSE)

</div>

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
├── train.py                         # Training entry point
├── test.py                          # Evaluation & predictive-entropy entry point
├── requirements.txt                 # Python dependencies
├── LICENSE                          # Apache License 2.0 (original code & trained weights)
├── THIRD_PARTY_LICENSES.md          # Third-party open-source, VLM backbone, & dataset notices
├── configs/                         # Per-dataset YAML configurations (16 datasets)
├── data_splits/                     # Exact train/val/test split & prompt tables (*.xlsx)
├── datasets/                        # Data loaders, preprocessing & prompt utilities
├── trainers/                        # W-PVLMedSeg architecture & VLM backbones
│   ├── local_cnn_encoder.py         # High-resolution local CNN stream
│   ├── global_pyramid_builder.py    # Multilevel global ViT feature pyramid
│   ├── w_pvl_sr_decoder.py          # Text-conditioned bridges & two-pass W-decoder
│   └── wpvlmedseg_unimedclip.py     # Main UniMedCLIP + PVL + W-decoder integration
├── scripts/                         # Batch scripts for efficiency, OOD, & ablations
├── utils/                           # DSC/NSD metrics, checkpoint download & profiling
├── biomedclip/ clip/ open_clip_lib/ # Vision-language backbone modules
├── comparison_with_sota_methods/    # Official upstream baseline links & reproduction protocol
└── assets/                          # Architecture diagrams, documentation & evaluation summaries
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

1. **Exact Splits & Text Prompts Included:** All 16 datasets' train/validation/test filename split tables (`10%`, `25%`, `50%`, `100%`) and text prompt annotations (`original` plus four perturbation sets) are included directly under [`data_splits/`](data_splits/).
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

Trained **W-PVLMedSeg** checkpoints and reproducibility artifacts (together with the mirrored frozen VLM backbone checkpoint for exact reproduction) are hosted at **[DanRuguo/W-PVLMedSeg](https://huggingface.co/DanRuguo/W-PVLMedSeg)**.

```bash
# Download pretrained VLM weights and trained W-PVLMedSeg checkpoints
python utils/download_hf_checkpoints.py --repo-id DanRuguo/W-PVLMedSeg

# Or download pretrained VLM backbone weights only
python utils/download_hf_checkpoints.py --repo-id DanRuguo/W-PVLMedSeg --include "checkpoints/*"
```

---

## Training & Evaluation

Run all commands from the repository root (`W-PVLMedSeg/`):

### 1. Limited-Label Data Efficiency (`10%`, `25%`, `50%`, `100%`)

```bash
# Train and evaluate across all 6 modalities and label budgets
bash scripts/run_data_efficiency.sh

# Single dataset example (BUSI across 10%, 25%, 50%, 100%)
bash scripts/run_data_efficiency.sh --dataset BUSI --data-percentages 10,25,50,100

# Evaluation only with downloaded checkpoints
bash scripts/run_data_efficiency.sh --dataset BUSI --data-percentage 100 --test-only
```

### 2. Cross-Dataset Same-Task Transfer

```bash
# Evaluate all 4 source-to-target modality transfer groups
bash scripts/run_domain_generalization.sh

# Evaluate a specific unseen OOD target using source-trained weights
bash scripts/run_domain_generalization.sh --modality ultrasound --target-dataset BUSBRA --test-only
```

### 3. Architectural Ablations, Prompt Sensitivity & Latency Profiling

```bash
# Multi-seed structural and component ablations
bash scripts/run_ablation.sh --datasets BUSI,Kvasir,BTMRI --data-percentage 25

# Prompt-perturbation stress tests
bash scripts/run_prompt_grounding_stress.sh

# Parameter, FLOPs, and synchronized GPU latency profiling
python utils/profile_efficiency.py --config configs/BUSI.yaml --device cuda
```

For official upstream links and the shared evaluation protocol of locally reproduced SOTA baselines (`ProLearn`, `FMISeg`, `STPNet`, `MTGT`), see [`comparison_with_sota_methods/README.md`](comparison_with_sota_methods/README.md).

---

## License & Third-Party Notices

- **Original Code & Trained W-PVLMedSeg Weights:** Released under the [Apache License 2.0](LICENSE).
- **Third-Party Code, Pretrained VLM Backbones & Datasets:** Bundled open-source modules (`MedCLIPSeg`, `CLIP`, `OpenCLIP`, `timm`, `SurfaceDice`), third-party pretrained VLM backbone checkpoints (`UniMed-CLIP`, `BiomedCLIP`, `PubMedCLIP`), and external medical imaging benchmarks remain subject to their respective upstream licenses and academic/research terms. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for complete copyright notices and attributions.

---

## Acknowledgements

This codebase builds upon open-source contributions from [UniMedCLIP](https://github.com/muzairkhattak/UniMed-CLIP), [MedCLIPSeg](https://github.com/HealthX-Lab/MedCLIPSeg), [MCADS-Decoder](https://github.com/saadwazir/MCADS-Decoder), and [nnWNet](https://github.com/Yanfeng-Zhou/nnWNet). We thank the original authors for releasing their code, pretrained weights, and benchmark definitions.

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
