# Installation

This codebase targets Python 3.10 and PyTorch 2.4+.

```bash
conda create -n wpvlmedseg python=3.10 -y
conda activate wpvlmedseg

# Choose the PyTorch build that matches your CUDA/runtime.
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
```

Keep datasets under `data/` and run training/evaluation from the repository root.
