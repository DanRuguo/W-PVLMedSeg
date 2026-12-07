# Comparison with State-of-the-Art Methods

To respect upstream authors' copyright and software licenses, third-party baseline repositories are **not** redistributed in this repository. Instead, please obtain each baseline directly from its official upstream repository listed below and apply our shared dataset splits and evaluation protocol for exact reproduction.

---

## 1. Official Upstream Baseline Repositories

### Locally Reproduced Cross-Dataset Transfer Baselines (Table 2)

| Method | Reference | Official Upstream Repository | Upstream License |
|:---|:---|:---|:---|
| **ProLearn** | *Alleviating Textual Reliance in Medical Language-guided Segmentation via Prototype-driven Semantic Approximation* (arXiv 2025) | [ShuchangYe-bib/ProLearn](https://github.com/ShuchangYe-bib/ProLearn) | MIT |
| **FMISeg** | *Frequency-domain Multi-modal Fusion for Language-guided Medical Image Segmentation* (MICCAI) | [demoyu123/FMISeg](https://github.com/demoyu123/FMISeg) | Upstream authors' terms |
| **STPNet** | *Scale-aware Text Prompt Network for Medical Image Segmentation* (IEEE TIP) | [HUANGLIZI/STPNet](https://github.com/HUANGLIZI/STPNet) | Upstream authors' terms |
| **MTGT** | *Multiscale Text Feature-Guided Transformer* | [zlxokok/MTGT](https://github.com/zlxokok/MTGT) | Upstream authors' terms |

### Prompt-Guided & Zero-Shot Medical Segmentation Baselines (Tables 1–3)

| Method | Official Upstream Repository | Usage in Paper |
|:---|:---|:---|
| **MedCLIPSeg** | [HealthX-Lab/MedCLIPSeg](https://github.com/HealthX-Lab/MedCLIPSeg) | Published descriptive-prompt benchmark numbers (Tables 1–2) and controlled mask-free fixed-prompt re-training on BUSI 25% & external breast ultrasound transfer (Table 3) |
| **BiomedParse** | [microsoft/BiomedParse](https://github.com/microsoft/BiomedParse) | Zero-shot foundation baseline evaluated under identical test splits |
| **MedCLIP-SAMv2** | [HealthX-Lab/MedCLIP-SAMv2](https://github.com/HealthX-Lab/MedCLIP-SAMv2) | Zero-shot foundation baseline evaluated under identical test splits |

---

## 2. Unified Local Reproduction Protocol

When reproducing `ProLearn`, `FMISeg`, `STPNet`, and `MTGT` on our 14-dataset cross-dataset transfer benchmark (4 source datasets + 10 unseen same-task OOD target datasets), align the following protocol settings with **W-PVLMedSeg**:

1. **Identical Splits & Text Prompts:** Use the exact train/validation/test filename lists and descriptive text prompts provided in [`../data_splits/<DATASET>/Prompts_Folder/`](../data_splits/) (`Train_text.xlsx`, `Val_text.xlsx`, and `Test_text_original.xlsx`).
2. **Source Training Domains:** Train separate source models on the 100% training split of the four source datasets (`BUSI`, `BTMRI`, `ISIC`, and `Kvasir`) for `100` epochs with `224 × 224` input resizing (or the baseline's native input resolution if mandated by fixed positional embeddings, before resizing predictions back to the original mask resolution), selecting the checkpoint with the best source validation DSC (`Val_Folder`).
3. **Zero-Adaptation OOD Evaluation:** Evaluate each source-selected checkpoint directly on its source `Test_Folder` and its corresponding unseen same-task target `Test_Folder` splits without target-domain fine-tuning, test-time augmentation, or post-processing:
   - `BUSI` (Breast Ultrasound) → `BUSBRA`, `BUSUC`, `BUID`, `UDIAT`
   - `BTMRI` (Brain Tumor MRI) → `BRISC`
   - `ISIC` (Dermoscopy) → `UWaterlooSkinCancer`
   - `Kvasir` (Colonoscopy Polyp) → `ColonDB`, `ClinicDB`, `CVC300`, `BKAI`
4. **Original-Resolution Metric Computation:** Resize predicted foreground probability maps back to each test image's native spatial resolution, binarize at threshold `0.5`, and compute per-image **DSC** and **NSD** (2-pixel tolerance on the 2D mask grid at unit pixel spacing `(1, 1)`) using [`../utils/eval.py`](../utils/eval.py).
