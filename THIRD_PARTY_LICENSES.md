# Third-Party Licenses and Notices

The original code and trained model weights of **W-PVLMedSeg** are released under the [Apache License 2.0](LICENSE).

This repository incorporates or adapts open-source modules from third-party projects and interfaces with external pretrained vision-language backbones and public medical imaging datasets. Their respective licenses, copyright notices, and usage terms are documented below.

---

## 1. Bundled or Adapted Open-Source Code Components

### 1.1 MedCLIPSeg (`train.py`, `test.py`, `datasets/`, `trainers/`)
- **Source:** [https://github.com/HealthX-Lab/MedCLIPSeg](https://github.com/HealthX-Lab/MedCLIPSeg)
- **License:** Apache License 2.0
- **Notes:** Training/evaluation scaffolding, probabilistic vision-language (PVL) adapter utilities, and prompt dataset formatting build upon the open-source MedCLIPSeg framework.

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

### 1.3 OpenCLIP & UniMed-CLIP (`open_clip_lib/`)
- **Sources:**
  - [https://github.com/mlfoundations/open_clip](https://github.com/mlfoundations/open_clip)
  - [https://github.com/muzairkhattak/UniMed-CLIP](https://github.com/muzairkhattak/UniMed-CLIP)
- **License:** MIT License (see [`open_clip_lib/LICENSE`](open_clip_lib/LICENSE))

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

### 1.4 PyTorch Image Models (`biomedclip/layers/`)
- **Source:** [https://github.com/huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) (`timm`)
- **Copyright:** Copyright 2019–2022 Ross Wightman
- **License:** Apache License 2.0

### 1.5 Surface Distance Metrics (`utils/SurfaceDice.py`)
- **Sources:**
  - [https://github.com/google-deepmind/surface-distance](https://github.com/google-deepmind/surface-distance)
  - Medical Segmentation Decathlon (`Surface_distance_based_measures.ipynb`)
- **License:** Apache License 2.0

---

## 2. Third-Party Pretrained Backbone Weights

The [Apache License 2.0](LICENSE) of this repository applies **only** to original **W-PVLMedSeg** source code and **W-PVLMedSeg**-trained model checkpoints. Third-party pretrained vision-language backbone weights loaded or mirrored for research reproducibility remain governed by their respective upstream licenses and academic/research usage terms:

- **UniMed-CLIP (`unimed_clip_vit_b16.pt`):** Released by [muzairkhattak/UniMed-CLIP](https://github.com/muzairkhattak/UniMed-CLIP) for research and educational use under upstream terms.
- **BiomedCLIP:** Released by Microsoft ([microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224), MIT License).
- **PubMedCLIP:** Released by [sarahESL/PubMedCLIP](https://github.com/sarahESL/PubMedCLIP) under upstream terms.

Users must comply with each upstream model provider's license before any commercial or clinical use.

---

## 3. Medical Imaging Datasets

To respect patient data governance and upstream dataset redistribution policies, **no raw medical images or patient scans are redistributed** in this public repository.

- This repository distributes **only** our exact train/validation/test filename split tables and text prompt annotations (`data_splits/<DATASET>/Prompts_Folder/*.xlsx`), which contain no raw image pixels or protected health information.
- Users must download raw images directly from the 16 official upstream dataset providers listed in [`assets/DATASETS.md`](assets/DATASETS.md) and abide by each dataset's original license, citation requirements, and data use agreement (e.g., research-only restrictions on `UDIAT`, `Kvasir-SEG`, `BKAI-IGH`, `ISIC`, and `QaTa-COV19`).
