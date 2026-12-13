# Dataset Preparation Guide

**W-PVLMedSeg** evaluates across **16 public 2D medical image segmentation datasets** spanning five imaging modalities (Chest X-ray, Pancreatic Endoscopic Ultrasound, Breast Ultrasound, Brain Tumor MRI, Colonoscopy Endoscopy, and Skin Dermoscopy).

To respect patient privacy, institutional governance, and upstream dataset licenses/data use agreements, **no raw medical images are redistributed in this repository**. Instead, we release all **140 exact split and prompt spreadsheets (`*.xlsx`)** directly under [`../data_splits/`](../data_splits/) (adapted from the Apache-2.0 benchmark split release of [MedCLIPSeg](https://github.com/HealthX-Lab/MedCLIPSeg)) and link to each dataset's official upstream distribution below.

---

## 1. Setting Up `data/`

1. Copy the provided split and prompt directories from `data_splits/` into `data/`:

```bash
mkdir -p data
cp -r data_splits/* data/
```

2. Download raw images and ground-truth masks from the official upstream dataset releases listed in Section 3 below.
3. Place the corresponding images and binary segmentation masks into `Train_Folder/`, `Val_Folder/`, and `Test_Folder/` matching the filenames recorded in each dataset's `Prompts_Folder/*.xlsx` files (for `EUS`, please refer directly to the original authors' EUS frame/annotation extraction script in the official [MedCLIPSeg repository](https://github.com/HealthX-Lab/MedCLIPSeg), also noted in [`../utils/preprocess_EUS.py`](../utils/preprocess_EUS.py)):

```text
data/
  <DATASET_FOLDER>/
    Prompts_Folder/
      Train_text.xlsx                  # 100% training split & text prompts
      Train_text_10.xlsx               # 10% label budget (data-efficiency datasets)
      Train_text_25.xlsx               # 25% label budget (data-efficiency datasets)
      Train_text_50.xlsx               # 50% label budget (data-efficiency datasets)
      Val_text.xlsx                    # Validation split & text prompts
      Test_text_original.xlsx          # Standard test split & descriptive prompts
      Test_text_overdescriptive.xlsx   # Prompt-perturbation stress test
      Test_text_underdescriptive.xlsx  # Prompt-perturbation stress test
      Test_text_missing_location.xlsx  # Prompt-perturbation stress test
      Test_text_contradictory.xlsx     # Prompt-perturbation stress test
    Train_Folder/
      img/
        <image_files>
      label/
        <mask_files>
    Val_Folder/
      img/
        <image_files>
      label/
        <mask_files>
    Test_Folder/
      img/
        <image_files>
      label/
        <mask_files>
```

---

## 2. Dataset Split Summary

For the six data-efficiency benchmarks (`BUSI`, `BTMRI`, `ISIC`, `Kvasir`, `Covid19`, `EUS`), `Train` and `Validation` tuples indicate `(10%, 25%, 50%)` subset counts, while `100%` corresponds to twice the `50%` split (`Train_text.xlsx` / `Val_text.xlsx`).

| Config Folder | Benchmark Dataset | Train (`10%, 25%, 50%` or `100%`) | Validation | Test | Modality | Organ | Role |
|:--|:--|--:|--:|--:|:--|:--|:--|
| `BUSI` | BUSI | (62, 156, 312) / 625 | (7, 19, 39) / 78 | 78 | Ultrasound | Breast | Efficiency & OOD Source |
| `BTMRI` | Figshare Brain Tumor MRI | (273, 684, 1,369) / 2,739 | (132, 330, 660) / 1,320 | 1,005 | MRI | Brain | Efficiency & OOD Source |
| `ISIC` | ISIC 2018 (Task 1) | (80, 202, 404) / 808 | (9, 22, 45) / 90 | 379 | Dermoscopy | Skin | Efficiency & OOD Source |
| `Kvasir` | Kvasir-SEG | (80, 200, 400) / 800 | (10, 25, 50) / 100 | 100 | Endoscopy | Colon | Efficiency & OOD Source |
| `Covid19` | QaTa-COV19 | (571, 1,429, 2,858) / 5,716 | (142, 357, 714) / 1,429 | 2,113 | X-ray | Chest | Efficiency |
| `EUS` | Pancreatic EUS | (2,631, 6,579, 13,159) / 26,318 | (175, 439, 879) / 1,758 | 10,090 | Ultrasound | Pancreas | Efficiency |
| `BUSUC` | BUS-UC | 567 | 122 | 122 | Ultrasound | Breast | Unseen OOD Target |
| `BUSBRA` | BUS-BRA | 1,311 | 282 | 282 | Ultrasound | Breast | Unseen OOD Target |
| `BUID` | BUID | 162 | 35 | 35 | Ultrasound | Breast | Unseen OOD Target |
| `UDIAT` | UDIAT (Dataset B) | 113 | 25 | 25 | Ultrasound | Breast | Unseen OOD Target |
| `BRISC` | BRISC | 4,000 | 1,000 | 1,000 | MRI | Brain | Unseen OOD Target |
| `UWaterlooSkinCancer` | Waterloo Skin Cancer | 132 | 0 | 41 | Dermoscopy | Skin | Unseen OOD Target |
| `ColonDB` | CVC-ColonDB | 20 | 0 | 360 | Endoscopy | Colon | Unseen OOD Target |
| `ClinicDB` | CVC-ClinicDB | 490 | 61 | 61 | Endoscopy | Colon | Unseen OOD Target |
| `CVC300` | CVC-300 (EndoScene) | 6 | 0 | 60 | Endoscopy | Colon | Unseen OOD Target |
| `BKAI` | BKAI-IGH NeoPolyp | 799 | 100 | 100 | Endoscopy | Colon | Unseen OOD Target |

---

## 3. Official Upstream Dataset Sources & Licensing Notice

Please obtain raw images directly from the official publications/portals below and comply with each dataset's original license, citation terms, and non-commercial / academic data use agreements (for example, `UDIAT` requires institutional research compliance, and `Kvasir-SEG` / `BKAI-IGH` are restricted to research and educational purposes).

| Config Folder | Dataset | Official Publication / Access Reference |
|:--|:--|:--|
| `BUSI` | BUSI | https://pubmed.ncbi.nlm.nih.gov/31867417/ |
| `BTMRI` | Figshare Brain Tumor MRI | https://figshare.com/articles/dataset/brain_tumor_dataset/1512427 |
| `ISIC` | ISIC 2018 | https://challenge.isic-archive.com/data/#2018 / https://arxiv.org/abs/1902.03368 |
| `Kvasir` | Kvasir-SEG | https://datasets.simula.no/kvasir-seg/ / https://arxiv.org/abs/1911.07069 |
| `Covid19` | QaTa-COV19 | https://www.kaggle.com/datasets/aysendegerli/qatacov19-dataset / https://arxiv.org/abs/2202.10185 |
| `EUS` | Pancreatic EUS | https://www.spiedigitallibrary.org/conference-proceedings-of-spie/11583/2581321/Endoscopic-ultrasound-database-of-the-pancreas/10.1117/12.2581321.full |
| `BUSUC` | BUS-UC | https://www.sciencedirect.com/science/article/pii/S0952197623014768 |
| `BUSBRA` | BUS-BRA | https://aapm.onlinelibrary.wiley.com/doi/10.1002/mp.16812 |
| `BUID` | BUID | https://www.sciencedirect.com/science/article/pii/S0010482522011465 |
| `UDIAT` | UDIAT (Dataset B) | https://www.sciencedirect.com/science/article/pii/S174680942030183X |
| `BRISC` | BRISC | https://arxiv.org/abs/2506.14318 |
| `UWaterlooSkinCancer` | Waterloo Skin Cancer | https://uwaterloo.ca/vision-image-processing-lab/research-demos/skin-cancer-detection / https://ieeexplore.ieee.org/document/6937161 |
| `ColonDB` | CVC-ColonDB | https://ieeexplore.ieee.org/document/7294676 |
| `ClinicDB` | CVC-ClinicDB | https://refbase.cvc.uab.es/files/BSF2015.pdf |
| `CVC300` | CVC-300 (EndoScene) | https://arxiv.org/abs/1612.00799 |
| `BKAI` | BKAI-IGH NeoPolyp | https://www.kaggle.com/competitions/bkai-igh-neopolyp / https://arxiv.org/abs/2107.05023 |
