# ============================================================
# PHASE 4 — EVALUATION & EXPLAINABILITY (GRAD-CAM)
# Pneumonia Detection with ResNet50 + FastAI
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import torch
import cv2
from pathlib import Path
from fastai.vision.all import *
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

MODEL_PATH = Path("models/pneumonia_resnet50.pkl")
DATA_PATH  = Path("data/chest_xray")
OUT_DIR    = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["NORMAL", "BACTERIA", "VIRUS"]

# ============================================================
# SECTION 1: Load Model & Run Inference on Test Set
# ============================================================

learn = load_learner(MODEL_PATH)
learn.dls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Get all test images
test_files = get_image_files(DATA_PATH / "test")
test_dl    = learn.dls.test_dl(test_files)

preds_raw, _ = learn.get_preds(dl=test_dl, with_decoded=False)
preds_class  = preds_raw.argmax(dim=1).numpy()
preds_proba  = preds_raw.numpy()

# Ground truth labels
true_labels = np.array([CLASS_NAMES.index(parent_label(f)) for f in test_files])

print(f"Test samples : {len(true_labels)}")
print(f"Predictions  : {len(preds_class)}")

# ============================================================
# SECTION 2: Confusion Matrix
# ============================================================

cm_matrix = confusion_matrix(true_labels, preds_class)

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm_matrix,
    annot       = True,
    fmt         = "d",
    cmap        = "Greens",
    xticklabels = CLASS_NAMES,
    yticklabels = CLASS_NAMES,
    linewidths  = 0.5,
    linecolor   = "white",
)
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.title("Confusion Matrix — Test Set", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# ============================================================
# SECTION 3: Classification Report
# ============================================================

report = classification_report(true_labels, preds_class, target_names=CLASS_NAMES, digits=4)
print("\n" + "=" * 50)
print("CLASSIFICATION REPORT")
print("=" * 50)
print(report)

# Save report to text file
with open(OUT_DIR / "classification_report.txt", "w") as f:
    f.write(report)

# ============================================================
# SECTION 4: ROC-AUC Curves (One-vs-Rest)
# ============================================================

# One-hot encode true labels
n_classes  = len(CLASS_NAMES)
true_ohe   = np.eye(n_classes)[true_labels]

plt.figure(figsize=(8, 6))
colors = ["#4ade80", "#f87171", "#fb923c"]

for i, (cls, color) in enumerate(zip(CLASS_NAMES, colors)):
    fpr, tpr, _ = roc_curve(true_ohe[:, i], preds_proba[:, i])
    auc          = roc_auc_score(true_ohe[:, i], preds_proba[:, i])
    plt.plot(fpr, tpr, label=f"{cls}  (AUC = {auc:.3f})", color=color, linewidth=2)

plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random baseline")
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC-AUC Curves — One-vs-Rest", fontsize=14, fontweight="bold")
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig(OUT_DIR / "roc_auc.png", dpi=150, bbox_inches="tight")
plt.show()

mean_auc = roc_auc_score(true_ohe, preds_proba, average="macro", multi_class="ovr")
print(f"\nMean AUC (macro, OvR): {mean_auc:.4f}")

# ============================================================
# SECTION 5: Grad-CAM Visualization
# ============================================================

def generate_gradcam(img_path, learn, class_idx=None):
    """
    Generate Grad-CAM heatmap for a single image.
    Returns: original image (numpy), heatmap overlay (numpy), predicted class, confidence
    """
    # Load and preprocess image
    img_pil  = PILImage.create(img_path)
    pred, pred_idx, probs = learn.predict(img_pil)

    if class_idx is None:
        class_idx = int(pred_idx)

    # Prepare tensor
    img_tensor = learn.dls.test_dl([img_path]).one_batch()[0]

    # Target the last conv layer of ResNet50
    target_layers = [learn.model[0][-1][-1].conv3]

    cam = GradCAM(model=learn.model, target_layers=target_layers)

    # Compute Grad-CAM
    grayscale_cam = cam(
        input_tensor  = img_tensor,
        targets       = None,          # uses top predicted class
    )[0]  # shape: (H, W)

    # Overlay on original image
    img_np = np.array(img_pil.convert("RGB").resize((224, 224))) / 255.0
    overlay = show_cam_on_image(img_np.astype(np.float32), grayscale_cam, use_rgb=True)

    return img_np, overlay, pred, float(probs[pred_idx])


def plot_gradcam_examples(n_per_class=2):
    """Show Grad-CAM for n examples from each class."""
    fig, axes = plt.subplots(
        len(CLASS_NAMES) * n_per_class, 3,
        figsize=(10, len(CLASS_NAMES) * n_per_class * 3)
    )
    fig.suptitle("Grad-CAM Visualizations — Test Set", fontsize=14, fontweight="bold")

    col_labels = ["Original X-Ray", "Grad-CAM Overlay", "Activation Map"]
    for ax, lbl in zip(axes[0], col_labels):
        ax.set_title(lbl, fontsize=11, fontweight="bold")

    row = 0
    for cls_name in CLASS_NAMES:
        cls_files = [f for f in test_files if parent_label(f) == cls_name]
        samples   = np.random.choice(cls_files, min(n_per_class, len(cls_files)), replace=False)

        for img_path in samples:
            img_np, overlay, pred, conf = generate_gradcam(img_path, learn)
            correct = pred == cls_name

            # Original
            axes[row][0].imshow(img_np)
            axes[row][0].set_ylabel(
                f"True: {cls_name}\nPred: {pred} ({conf:.1%})\n{'✓' if correct else '✗'}",
                fontsize=9, rotation=0, labelpad=80, va="center",
                color="#4ade80" if correct else "#f87171"
            )
            axes[row][0].axis("off")

            # Overlay
            axes[row][1].imshow(overlay)
            axes[row][1].axis("off")

            # Raw heatmap (jet colormap)
            from pytorch_grad_cam import GradCAM as _GC
            img_tensor = learn.dls.test_dl([img_path]).one_batch()[0]
            target_layers = [learn.model[0][-1][-1].conv3]
            cam_raw = _GC(model=learn.model, target_layers=target_layers)
            gray_cam = cam_raw(input_tensor=img_tensor)[0]
            axes[row][2].imshow(gray_cam, cmap="jet")
            axes[row][2].axis("off")

            row += 1

    plt.tight_layout()
    plt.savefig(OUT_DIR / "gradcam_examples.png", dpi=150, bbox_inches="tight")
    plt.show()

plot_gradcam_examples(n_per_class=2)

# ============================================================
# SECTION 6: Top Misclassified Cases
# ============================================================

print("\nTop 10 Most Confused Predictions:")
wrong_mask  = (preds_class != true_labels)
wrong_files = [f for f, m in zip(test_files, wrong_mask) if m]
wrong_conf  = [preds_proba[i].max() for i, m in enumerate(wrong_mask) if m]

# Sort by highest confidence wrong prediction
sorted_wrong = sorted(zip(wrong_conf, wrong_files), reverse=True)[:10]
for conf, fpath in sorted_wrong:
    true_cls = parent_label(fpath)
    pred_cls = CLASS_NAMES[preds_proba[test_files.index(fpath)].argmax()]
    print(f"  True: {true_cls:10s}  Pred: {pred_cls:10s}  Confidence: {conf:.1%}  File: {fpath.name}")

print("\nPhase 4 complete. All plots saved to outputs/")
