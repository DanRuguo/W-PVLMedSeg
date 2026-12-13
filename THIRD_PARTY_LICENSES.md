# Third-Party Licenses and Notices

All **original W-PVLMedSeg source code** (`trainers/local_cnn_encoder.py`, `trainers/global_pyramid_builder.py`, `trainers/w_pvl_decoder.py`, `trainers/w_pvl_sr_decoder.py`, W-PVLMedSeg integration modules, per-dataset YAML configurations, and original evaluation/profiling scripts) is released under the [Apache License 2.0](LICENSE).

This repository also incorporates or adapts open-source modules from third-party projects and interfaces with external pretrained vision-language backbones and public medical imaging datasets. Each third-party component remains governed by its respective upstream license, copyright notice, and usage terms documented below.

---

## 1. Bundled or Adapted Third-Party Code & Split Metadata

### 1.1 MedCLIPSeg (`trainers/layers.py`, `trainers/wpvlmedseg_*.py`, `utils/main_utils.py`, `utils/eval.py`, `data_splits/`)
- **Source:** [https://github.com/HealthX-Lab/MedCLIPSeg](https://github.com/HealthX-Lab/MedCLIPSeg)
- **License:** Apache License 2.0
- **Notes:** Probabilistic vision-language (PVL) adapter scaffolding, VLM wrapper interfaces, configuration/evaluation helpers, and the base train/validation/test filename split and descriptive prompt spreadsheets under `data_splits/<DATASET>/Prompts_Folder/*.xlsx` build upon the open-source MedCLIPSeg benchmark release (Koleilat et al., 2026). `utils/preprocess_EUS.py` is a placeholder directing users to the official MedCLIPSeg repository for the original EUS frame extraction script, while `datasets/`, `train.py`, and `test.py` are placeholders during an ongoing journal extension.

### 1.2 OpenAI CLIP (`clip/`)
- **Source:** [https://github.com/openai/CLIP](https://github.com/openai/CLIP)
- **License:** MIT License (see [`clip/LICENSE`](clip/LICENSE))

```text
MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 1.3 OpenCLIP / MetaCLIP & UniMed-CLIP Wrapper (`open_clip_lib/`)
- **Base OpenCLIP / MetaCLIP Code (`open_clip_lib/`):**
  - **Source:** [https://github.com/mlfoundations/open_clip](https://github.com/mlfoundations/open_clip)
  - **Copyright:** Copyright (c) 2012–2021 Gabriel Ilharco et al.; Copyright (c) Meta Platforms, Inc. and affiliates
  - **License:** MIT License (see [`open_clip_lib/LICENSE`](open_clip_lib/LICENSE))
- **UniMed-CLIP BiomedBERT Wrapper Adaptations (`open_clip_lib/factory.py`, `open_clip_lib/hf_model.py`, `open_clip_lib/hf_configs.py`):**
  - **Source:** [https://github.com/muzairkhattak/UniMed-CLIP](https://github.com/muzairkhattak/UniMed-CLIP) (via `MedCLIPSeg`)
  - **License:** Creative Commons Attribution-NonCommercial 4.0 International ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/))
  - **Important Notice:** While our original W-PVLMedSeg modules are licensed under Apache-2.0 and base OpenCLIP is MIT-licensed, the UniMed-CLIP wrapper adaptations in `open_clip_lib/` and upstream UniMed-CLIP checkpoints are governed by **CC BY-NC 4.0 (non-commercial research and educational use)**. For commercial use, replace the UniMed-CLIP wrapper/backbone with MIT/Apache-licensed backbones (e.g., standard `OpenCLIP`, `CLIP`, or `BiomedCLIP`) or obtain authorization from the UniMed-CLIP authors.

```text
MIT License

Copyright (c) 2012-2021 Gabriel Ilharco, Mitchell Wortsman, Nicholas Carlini, Rohan Taori, Achal Dave, Vaishaal Shankar, Hongseok Namkoong, John Miller, Hannaneh Hajishirzi, Ali Farhadi, Ludwig Schmidt
Copyright (c) Meta Platforms, Inc. and affiliates

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 1.4 PyTorch Image Models & Hugging Face Transformers (`biomedclip/`)
- **Vision Modules & Layers (`biomedclip/vision_modules.py`, `biomedclip/layers/`):**
  - **Source:** [https://github.com/huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) (`timm`)
  - **Copyright:** Copyright 2019–2022 Ross Wightman (with individual layer MIT/Apache notices preserved in-file)
  - **License:** Apache License 2.0
- **BERT Text Modules (`biomedclip/text_modules.py`, `biomedclip/text_module_utils.py`):**
  - **Source:** [https://github.com/huggingface/transformers](https://github.com/huggingface/transformers)
  - **Copyright:** Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team; Copyright (c) 2018 NVIDIA CORPORATION
  - **License:** Apache License 2.0

### 1.5 ScaleBlock Upsampling Module (`trainers/scale_block.py`)
- **Source:** Mobile Perception Systems Lab at TU/e (bundled via `MedCLIPSeg`)
- **Copyright:** Copyright (c) 2025 Mobile Perception Systems Lab at TU/e
- **License:** MIT License

```text
MIT License

Copyright (c) 2025 Mobile Perception Systems Lab at TU/e

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 1.6 Surface Distance Metrics (`utils/SurfaceDice.py`)
- **Sources:**
  - [https://github.com/google-deepmind/surface-distance](https://github.com/google-deepmind/surface-distance) (Copyright 2018 DeepMind Technologies Limited)
  - Medical Segmentation Decathlon (`Surface_distance_based_measures.ipynb`)
- **License:** Apache License 2.0

---

## 2. External Pretrained Vision-Language Backbone Weights

No third-party pretrained VLM backbone checkpoints are redistributed in this GitHub repository. Users obtain external pretrained weights directly from their official upstream releases under each provider's license terms:

- **UniMed-CLIP (`unimed_clip_vit_b16.pt`):** Released by [muzairkhattak/UniMed-CLIP](https://github.com/muzairkhattak/UniMed-CLIP) under **CC BY-NC 4.0** (non-commercial research and educational use).
- **BiomedCLIP:** Released by Microsoft ([microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)) under the **MIT License**.
- **PubMedCLIP (`PubMedCLIP_ViT32.pth`):** Released by [sarahESL/PubMedCLIP](https://github.com/sarahESL/PubMedCLIP) under the **MIT License**.
- **OpenAI CLIP:** Released by [openai/CLIP](https://github.com/openai/CLIP) under the **MIT License**.

---

## 3. Medical Imaging Datasets & Qualitative Figures

To respect patient privacy, institutional data governance, and upstream dataset redistribution policies, **no raw medical images or patient datasets are redistributed** in this public repository:

- This repository distributes **only** filename split tables and synthetic/template text prompt annotations (`data_splits/<DATASET>/Prompts_Folder/*.xlsx`), which contain no raw image pixels or protected health information (PHI).
- The composite qualitative comparison figure (`assets/WPVLMedSeg_Seg.png`) reproduces a small number of de-identified benchmark test examples solely for academic illustration in connection with our AAAI 2027 paper, with full dataset citations in the paper and [`assets/DATASETS.md`](assets/DATASETS.md).
- Users must download raw images directly from the 16 official upstream dataset providers listed in [`assets/DATASETS.md`](assets/DATASETS.md) and comply with each dataset's original license, citation requirements, and non-commercial / academic data use agreements (including `UDIAT`, `Kvasir-SEG`, `BKAI-IGH`, `ISIC`, and `QaTa-COV19`).
