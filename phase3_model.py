# ============================================================
# PHASE 3 — MODEL BUILDING & TRANSFER LEARNING
# Pneumonia Detection with ResNet50 + FastAI
# ============================================================

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from fastai.vision.all import *
from fastai.callback.tracker import EarlyStoppingCallback, SaveModelCallback
from sklearn.metrics import f1_score

DATA_PATH = Path("data/chest_xray")
IMG_SIZE  = 224
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# ============================================================
# SECTION 1: Rebuild DataLoaders (from Phase 2)
# ============================================================

dls = ImageDataLoaders.from_folder(
    DATA_PATH,
    valid      = "val",
    item_tfms  = Resize(IMG_SIZE),
    batch_tfms = [
        *aug_transforms(flip_vert=False, max_rotate=10.0, max_zoom=1.1, max_lighting=0.2),
        Normalize.from_stats(*imagenet_stats),
    ],
    bs = 32,
)

print(f"Classes : {dls.vocab}")
print(f"Train   : {len(dls.train_ds)} images")
print(f"Val     : {len(dls.valid_ds)} images")

# ============================================================
# SECTION 2: Custom F1 Metric
# ============================================================

class MacroF1Score(Metric):
    """Macro-averaged F1 score — fairer than accuracy for imbalanced classes."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.preds  = []
        self.targs  = []

    def accumulate(self, learn):
        preds = learn.pred.argmax(dim=1).cpu().numpy()
        targs = learn.yb[0].cpu().numpy()
        self.preds.extend(preds)
        self.targs.extend(targs)

    @property
    def value(self):
        return f1_score(self.targs, self.preds, average="macro", zero_division=0)

    @property
    def name(self):
        return "f1_macro"

# ============================================================
# SECTION 3: Build the Learner with ResNet50
# ============================================================

learn = cnn_learner(
    dls,
    resnet50,                         # pretrained on ImageNet
    metrics   = [accuracy, MacroF1Score()],
    pretrained= True,                 # download weights if not cached
    path      = MODEL_DIR,
    model_dir = ".",
)

# Add class-weighted loss to handle imbalance
class_counts  = np.array([1341, 2530, 1345], dtype=np.float32)  # NORMAL, BACTERIA, VIRUS
class_weights = torch.tensor(1.0 / class_counts).to(learn.dls.device)
class_weights = class_weights / class_weights.sum() * len(class_counts)  # normalize
learn.loss_func = CrossEntropyLossFlat(weight=class_weights)

print("\nModel architecture (head only):")
print(learn.model[-1])   # shows the custom classification head

# ============================================================
# SECTION 4: Learning Rate Finder
# ============================================================

print("\nRunning LR Finder...")
suggested_lr = learn.lr_find(num_it=100)
print(f"Suggested LR: {suggested_lr.valley:.2e}")
plt.savefig("outputs/lr_finder.png", dpi=150, bbox_inches="tight")
plt.show()

# ============================================================
# SECTION 5: Phase A — Train Head Only (Backbone Frozen)
# ============================================================

print("\n--- PHASE A: Training classification head (backbone frozen) ---")

learn.fine_tune(
    epochs       = 3,
    base_lr      = 1e-3,
    freeze_epochs= 3,
    cbs          = [
        SaveModelCallback(monitor="f1_macro", fname="best_head"),
        EarlyStoppingCallback(monitor="f1_macro", patience=2),
    ]
)

# Show training results
learn.recorder.plot_loss()
plt.savefig("outputs/phase_a_loss.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nPhase A training complete.")
print(f"Best val accuracy : {max(learn.recorder.values[:, 1]):.4f}")

# ============================================================
# SECTION 6: Phase B — Fine-tune Entire Network
# ============================================================

print("\n--- PHASE B: Fine-tuning full network (discriminative LRs) ---")

# Unfreeze all layers
learn.unfreeze()

# Discriminative learning rates:
# - Early CNN layers (edges, textures)  → very low LR (don't destroy pretrained features)
# - Middle layers (shapes, parts)       → medium LR
# - Final layers + head (task-specific) → higher LR
lr_disc = slice(1e-6, 1e-4)   # (min_lr for early layers, max_lr for final layers)

learn.fit_one_cycle(
    n_epoch = 10,
    lr_max  = lr_disc,
    cbs     = [
        SaveModelCallback(monitor="f1_macro", fname="best_full"),
        EarlyStoppingCallback(monitor="f1_macro", patience=3),
    ]
)

learn.recorder.plot_loss()
plt.savefig("outputs/phase_b_loss.png", dpi=150, bbox_inches="tight")
plt.show()

# ============================================================
# SECTION 7: Save Final Model
# ============================================================

learn.load("best_full")
learn.export(MODEL_DIR / "pneumonia_resnet50.pkl")
print(f"\nModel saved to {MODEL_DIR}/pneumonia_resnet50.pkl")
print("Phase 3 complete. Proceed to Phase 4 — Evaluation.")
