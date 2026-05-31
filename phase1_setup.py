# ============================================================
# PHASE 1 — PROJECT SETUP & ENVIRONMENT
# Pneumonia Detection with ResNet50 + FastAI
# ============================================================

# ---------- STEP 1: Install dependencies ----------
# Run these in your terminal or Jupyter cell:
# !pip install fastai torch torchvision
# !pip install matplotlib seaborn gradio
# !pip install kaggle scikit-learn Pillow
# !pip install pytorch-grad-cam

# ---------- STEP 2: Imports ----------
import os
import random
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from fastai.vision.all import *

# ---------- STEP 3: Verify GPU ----------
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
if device == 'cuda':
    print(f"GPU Name   : {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory : {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# ---------- STEP 4: Set seeds for reproducibility ----------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
print(f"Seeds set to {SEED} for full reproducibility.")

# ---------- STEP 5: Kaggle dataset download ----------
# 1. Go to https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
# 2. Download kaggle.json API token from your Kaggle account settings
# 3. Place kaggle.json at ~/.kaggle/kaggle.json
# 4. Run the commands below:

# !mkdir -p ~/.kaggle
# !cp kaggle.json ~/.kaggle/
# !chmod 600 ~/.kaggle/kaggle.json
# !kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
# !unzip chest-xray-pneumonia.zip -d data/

# ---------- STEP 6: Folder structure check ----------
DATA_PATH = Path("data/chest_xray")
CLASSES   = ["NORMAL", "BACTERIA", "VIRUS"]

for split in ["train", "val", "test"]:
    split_path = DATA_PATH / split
    if split_path.exists():
        for cls in split_path.iterdir():
            count = len(list(cls.glob("*.jpeg")) + list(cls.glob("*.jpg")))
            print(f"  [{split}] {cls.name}: {count} images")
    else:
        print(f"  [{split}] folder NOT found — check your download path")

print("\nSetup complete. Proceed to Phase 2.")
