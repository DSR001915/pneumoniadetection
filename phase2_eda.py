# ============================================================
# PHASE 2 — EDA & DATA PREPROCESSING
# Pneumonia Detection with ResNet50 + FastAI
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from PIL import Image
from collections import Counter
from fastai.vision.all import *
from torch.utils.data import WeightedRandomSampler

DATA_PATH = Path("data/chest_xray")
CLASSES   = ["NORMAL", "BACTERIA", "VIRUS"]
IMG_SIZE  = 224

# ============================================================
# SECTION 1: Class Distribution Analysis
# ============================================================

def count_images(split):
    """Count images per class for a given split folder."""
    counts = {}
    split_path = DATA_PATH / split
    for cls_folder in sorted(split_path.iterdir()):
        imgs = list(cls_folder.glob("*.jpeg")) + list(cls_folder.glob("*.jpg"))
        counts[cls_folder.name] = len(imgs)
    return counts

train_counts = count_images("train")
val_counts   = count_images("val")
test_counts  = count_images("test")

print("=" * 40)
print("CLASS DISTRIBUTION")
print("=" * 40)
for split, counts in [("Train", train_counts), ("Val", val_counts), ("Test", test_counts)]:
    print(f"\n{split}:")
    for cls, n in counts.items():
        print(f"  {cls:10s}: {n:5d} images")

# Plot class distribution bar chart
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
colors = ["#4ade80", "#f87171", "#fb923c"]
for ax, (split, counts) in zip(axes, [("Train", train_counts), ("Val", val_counts), ("Test", test_counts)]):
    bars = ax.bar(counts.keys(), counts.values(), color=colors[:len(counts)])
    ax.set_title(f"{split} Set", fontsize=13, fontweight="bold")
    ax.set_ylabel("Image Count")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                str(int(bar.get_height())), ha="center", fontsize=10)
plt.suptitle("Class Distribution Across Splits", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/class_distribution.png", dpi=150, bbox_inches="tight")
plt.show()

# ============================================================
# SECTION 2: Visualize Sample Images
# ============================================================

def show_sample_images(split="train", n_per_class=3):
    """Display a grid of sample images per class."""
    fig, axes = plt.subplots(len(CLASSES), n_per_class, figsize=(n_per_class * 3, len(CLASSES) * 3))
    fig.suptitle(f"Sample Images — {split} set", fontsize=14, fontweight="bold")

    for row, cls in enumerate(CLASSES):
        cls_folder = DATA_PATH / split / cls
        imgs = list(cls_folder.glob("*.jpeg")) + list(cls_folder.glob("*.jpg"))
        sample_imgs = np.random.choice(imgs, min(n_per_class, len(imgs)), replace=False)

        for col, img_path in enumerate(sample_imgs):
            img = Image.open(img_path).convert("RGB")
            axes[row][col].imshow(img, cmap="gray")
            axes[row][col].axis("off")
            if col == 0:
                axes[row][col].set_ylabel(cls, fontsize=11, fontweight="bold",
                                          color=colors[row], rotation=90, labelpad=10)
    plt.tight_layout()
    plt.savefig("outputs/sample_images.png", dpi=150, bbox_inches="tight")
    plt.show()

show_sample_images("train")

# ============================================================
# SECTION 3: Image Size Analysis
# ============================================================

def analyze_image_sizes(split="train", max_samples=200):
    """Check if image dimensions are uniform across the dataset."""
    sizes = []
    for cls_folder in (DATA_PATH / split).iterdir():
        imgs = list(cls_folder.glob("*.jpeg")) + list(cls_folder.glob("*.jpg"))
        for img_path in imgs[:max_samples // len(list((DATA_PATH/split).iterdir()))]:
            with Image.open(img_path) as img:
                sizes.append(img.size)  # (width, height)

    widths  = [s[0] for s in sizes]
    heights = [s[1] for s in sizes]
    print(f"\nImage Size Stats ({split}):")
    print(f"  Width  — min: {min(widths)}, max: {max(widths)}, mean: {np.mean(widths):.0f}")
    print(f"  Height — min: {min(heights)}, max: {max(heights)}, mean: {np.mean(heights):.0f}")
    print(f"  Most common size: {Counter(sizes).most_common(1)[0]}")

    # Plot size scatter
    plt.figure(figsize=(7, 4))
    plt.scatter(widths, heights, alpha=0.4, s=10, color="#3b82f6")
    plt.xlabel("Width (px)")
    plt.ylabel("Height (px)")
    plt.title("Image Size Distribution")
    plt.savefig("outputs/image_sizes.png", dpi=150, bbox_inches="tight")
    plt.show()

analyze_image_sizes("train")

# ============================================================
# SECTION 4: FastAI DataBlock with Augmentations
# ============================================================

dblock = DataBlock(
    blocks     = (ImageBlock, CategoryBlock),
    get_items  = get_image_files,
    splitter   = GrandparentSplitter(valid_name="val"),
    get_y      = parent_label,
    item_tfms  = Resize(IMG_SIZE),
    batch_tfms = [
        # Horizontal flip ONLY (not vertical — X-rays are never flipped vertically)
        *aug_transforms(
            flip_vert    = False,
            max_rotate   = 10.0,   # slight rotation to mimic positioning variation
            max_zoom     = 1.1,    # subtle zoom — lungs always fill most of frame
            max_lighting = 0.2,    # brightness/contrast variation for exposure differences
            max_warp     = 0.0,    # no warping — medical images must not be distorted
        ),
        Normalize.from_stats(*imagenet_stats),  # normalize with ImageNet mean/std
    ]
)

dls = dblock.dataloaders(DATA_PATH, bs=32)

print(f"\nClasses found: {dls.vocab}")
print(f"Train batches: {len(dls.train)}")
print(f"Val batches  : {len(dls.valid)}")
dls.show_batch(max_n=9, figsize=(9, 9))
plt.savefig("outputs/augmented_batch.png", dpi=150, bbox_inches="tight")

# ============================================================
# SECTION 5: Handle Class Imbalance — WeightedRandomSampler
# ============================================================

# Compute class weights (inverse of class frequency)
class_counts  = np.array(list(train_counts.values()), dtype=np.float32)
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum()  # normalize

print("\nClass Weights (for sampler):")
for cls, w in zip(train_counts.keys(), class_weights):
    print(f"  {cls:10s}: {w:.4f}")

# Build sample weights for every training image
train_labels = [parent_label(p) for p in get_image_files(DATA_PATH / "train")]
label_to_idx = {cls: i for i, cls in enumerate(sorted(set(train_labels)))}
sample_weights = [class_weights[label_to_idx[lbl]] for lbl in train_labels]

sampler = WeightedRandomSampler(
    weights     = torch.tensor(sample_weights),
    num_samples = len(sample_weights),
    replacement = True
)
# sampler can be passed to DataLoader if using raw PyTorch pipeline

print("\nPhase 2 complete. DataLoaders ready.")
print(f"Train size: {len(dls.train_ds)}, Val size: {len(dls.valid_ds)}")
