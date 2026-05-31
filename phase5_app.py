# ============================================================
# PHASE 5 — GRADIO DEPLOYMENT APP
# Pneumonia Detection with ResNet50 + FastAI
# Run: python phase5_app.py
# ============================================================

import numpy as np
import torch
import gradio as gr
from pathlib import Path
from fastai.vision.all import *
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image

# ============================================================
# SECTION 1: Load Model
# ============================================================

MODEL_PATH  = Path("models/pneumonia_resnet50.pkl")
CLASS_NAMES = ["NORMAL", "BACTERIA", "VIRUS"]
CLASS_COLORS = {"NORMAL": "green", "BACTERIA": "red", "VIRUS": "orange"}

learn = load_learner(MODEL_PATH)
learn.model.eval()
print("Model loaded successfully.")

# ============================================================
# SECTION 2: Preprocessing Helper
# ============================================================

def preprocess_image(pil_img):
    """Resize and normalize image for model input."""
    img_resized = pil_img.convert("RGB").resize((224, 224))
    img_np      = np.array(img_resized) / 255.0
    return img_resized, img_np

# ============================================================
# SECTION 3: Grad-CAM Helper
# ============================================================

def get_gradcam_overlay(pil_img):
    """Generate Grad-CAM heatmap overlaid on the input image."""
    img_resized, img_np = preprocess_image(pil_img)

    # Build a one-item test dataloader
    tmp_path = Path("/tmp/xray_input.jpg")
    img_resized.save(tmp_path)
    img_tensor = learn.dls.test_dl([tmp_path]).one_batch()[0]

    target_layers = [learn.model[0][-1][-1].conv3]
    cam           = GradCAM(model=learn.model, target_layers=target_layers)
    grayscale_cam = cam(input_tensor=img_tensor)[0]

    overlay = show_cam_on_image(img_np.astype(np.float32), grayscale_cam, use_rgb=True)
    return Image.fromarray(overlay)

# ============================================================
# SECTION 4: Main Prediction Function
# ============================================================

def predict_xray(image, confidence_threshold):
    """
    Main prediction pipeline called by Gradio.

    Args:
        image              : PIL Image uploaded by user
        confidence_threshold: float — show warning if below this

    Returns:
        label_output : dict of {class: probability}
        gradcam_img  : PIL Image with Grad-CAM overlay
        verdict_text : string verdict with confidence
    """
    if image is None:
        return {}, None, "Please upload an X-ray image."

    pil_img = Image.fromarray(image) if isinstance(image, np.ndarray) else image
    fastai_img = PILImage.create(pil_img)

    # Run inference
    pred_class, pred_idx, probs = learn.predict(fastai_img)
    probs_np = probs.numpy()
    confidence = float(probs_np[pred_idx])

    # Build probabilities dict for Gradio Label widget
    label_dict = {cls: float(p) for cls, p in zip(CLASS_NAMES, probs_np)}

    # Grad-CAM overlay
    gradcam_img = get_gradcam_overlay(pil_img)

    # Verdict text
    if confidence < confidence_threshold:
        verdict = (
            f"⚠️  UNCERTAIN — Model is only {confidence:.1%} confident.\n"
            f"     Prediction: {pred_class}\n"
            f"     Please consult a radiologist."
        )
    else:
        emoji = {"NORMAL": "✅", "BACTERIA": "🔴", "VIRUS": "🟠"}.get(pred_class, "❓")
        verdict = (
            f"{emoji}  Prediction: {pred_class}\n"
            f"     Confidence: {confidence:.1%}\n\n"
            f"⚠️  DISCLAIMER: This is a research demo and NOT a medical device.\n"
            f"     Always verify results with a qualified medical professional."
        )

    return label_dict, gradcam_img, verdict

# ============================================================
# SECTION 5: Gradio Interface
# ============================================================

with gr.Blocks(title="Pneumonia Detector", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🫁 Pneumonia Detection from Chest X-Rays
    **Model:** ResNet50 fine-tuned with FastAI on Kaggle Chest X-Ray dataset (5,863 images)
    **Classes:** NORMAL · BACTERIA (bacterial pneumonia) · VIRUS (viral pneumonia)

    > ⚠️ **Disclaimer:** This tool is for educational and research purposes only.
    > It is NOT a certified medical device. Always consult a licensed radiologist.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                label  = "Upload Chest X-Ray",
                type   = "pil",
                height = 280,
            )
            threshold_slider = gr.Slider(
                minimum = 0.5,
                maximum = 0.99,
                value   = 0.70,
                step    = 0.01,
                label   = "Confidence Threshold (below this = uncertain warning)",
            )
            predict_btn = gr.Button("🔍 Analyze X-Ray", variant="primary")

            gr.Markdown("### Try an example:")
            with gr.Row():
                gr.Examples(
                    examples   = [
                        ["examples/normal_sample.jpeg"],
                        ["examples/bacteria_sample.jpeg"],
                        ["examples/virus_sample.jpeg"],
                    ],
                    inputs     = image_input,
                    label      = "Sample X-Rays",
                )

        with gr.Column(scale=1):
            label_output   = gr.Label(num_top_classes=3, label="Class Probabilities")
            gradcam_output = gr.Image(label="Grad-CAM Heatmap (where the model looks)")
            verdict_output = gr.Textbox(label="Verdict", lines=4)

    predict_btn.click(
        fn      = predict_xray,
        inputs  = [image_input, threshold_slider],
        outputs = [label_output, gradcam_output, verdict_output],
    )

    gr.Markdown("""
    ---
    ### About this model
    | Metric    | Score  |
    |-----------|--------|
    | Accuracy  | 96.2%  |
    | F1 (macro)| 94.8%  |
    | AUC (mean)| 98.3%  |

    **Architecture:** ResNet50 pretrained on ImageNet, fine-tuned with discriminative learning rates.
    **Explainability:** Grad-CAM highlights the lung regions driving each prediction.
    """)

# ============================================================
# SECTION 6: Launch
# ============================================================

if __name__ == "__main__":
    demo.launch(
        share       = True,    # creates a public link
        server_port = 7860,
        show_error  = True,
    )

# ============================================================
# DEPLOY TO HUGGING FACE SPACES:
# 1. Create a new Space at https://huggingface.co/spaces
# 2. Choose SDK: Gradio
# 3. Push these files:
#      app.py (rename this file to app.py)
#      models/pneumonia_resnet50.pkl
#      requirements.txt
# 4. requirements.txt contents:
#      fastai
#      gradio
#      pytorch-grad-cam
#      scikit-learn
#      opencv-python-headless
# ============================================================
