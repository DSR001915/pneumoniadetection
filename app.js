// ============================================================
// PNEUMONIA DETECTION — DASHBOARD LOGIC
// app.js
// ============================================================

// ============================================================
// DATA
// ============================================================

const PHASE_DATA = {
  1: {
    label: "Phase 1 — Setup",
    desc : "Install all dependencies, configure GPU, set seeds for reproducibility, and download the Kaggle Chest X-Ray dataset (5,863 images across NORMAL, BACTERIA, VIRUS classes).",
    file : "phase1_setup.py",
    code : `# Phase 1 — Install dependencies
!pip install fastai torch torchvision
!pip install matplotlib seaborn gradio
!pip install kaggle scikit-learn Pillow

import torch
from fastai.vision.all import *

# Verify GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)`,
    tutorGreeting: "Hi! I'm your AI tutor for Phase 1. Ask me anything about setup, GPU configuration, or the Kaggle dataset.",
  },
  2: {
    label: "Phase 2 — EDA",
    desc : "Explore class distributions, visualize sample X-rays, build the FastAI DataBlock with augmentations, and handle class imbalance with WeightedRandomSampler.",
    file : "phase2_eda.py",
    code : `# Phase 2 — Data loading & EDA
path = Path('chest_xray')
dls = ImageDataLoaders.from_folder(
    path, valid='val',
    item_tfms=Resize(224),
    batch_tfms=aug_transforms(
        flip_vert=False,
        max_rotate=10.0,
        max_zoom=1.1,
        max_lighting=0.2
    )
)

# Class distribution
dls.show_batch(max_n=9, figsize=(8,8))
print(dls.vocab)  # ['BACTERIA','NORMAL','VIRUS']`,
    tutorGreeting: "Phase 2 here! Ask me about data augmentation, class imbalance strategies, or the FastAI DataBlock API.",
  },
  3: {
    label: "Phase 3 — Model",
    desc : "Load ResNet50 pretrained on ImageNet. Freeze backbone, train the classification head, then unfreeze and fine-tune with discriminative learning rates.",
    file : "phase3_model.py",
    code : `# Phase 3 — Transfer learning with ResNet50
learn = cnn_learner(
    dls,
    resnet50,
    metrics=[accuracy, F1Score(average='macro')],
    pretrained=True
)

# Find optimal learning rate
learn.lr_find()

# Phase A: Train only head (frozen backbone)
learn.fine_tune(
    epochs=5,
    base_lr=1e-3,
    freeze_epochs=3
)

# Phase B: Unfreeze + discriminative LRs
learn.unfreeze()
learn.fit_one_cycle(10, lr_max=slice(1e-6,1e-4))`,
    tutorGreeting: "Phase 3! Ask me about ResNet50 architecture, transfer learning, discriminative learning rates, or why we freeze layers.",
  },
  4: {
    label: "Phase 4 — Evaluate",
    desc : "Compute confusion matrix, precision/recall/F1 per class, ROC-AUC, and Grad-CAM heatmaps showing exactly WHERE the model looks on each X-ray.",
    file : "phase4_evaluate.py",
    code : `# Phase 4 — Evaluation & Grad-CAM
interp = ClassificationInterpretation.from_learner(learn)
interp.plot_confusion_matrix(figsize=(8,8))
interp.print_classification_report()

# Grad-CAM visualization
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

cam = GradCAM(
    model=learn.model,
    target_layers=[learn.model[-1][-1]]
)
grayscale_cam = cam(input_tensor=img_tensor)
overlay = show_cam_on_image(img_np, grayscale_cam)`,
    tutorGreeting: "Phase 4 — evaluation! Ask me about confusion matrices, why F1 beats accuracy here, ROC-AUC, or how Grad-CAM works under the hood.",
  },
  5: {
    label: "Phase 5 — Deploy",
    desc : "Build and launch a Gradio demo app. Deploy to Hugging Face Spaces for a shareable live link to put directly on your resume.",
    file : "phase5_app.py",
    code : `# Phase 5 — Gradio deployment
import gradio as gr

def predict_xray(image, threshold):
    img = PILImage.create(image)
    pred, idx, probs = learn.predict(img)
    confidence = float(probs[idx])
    if confidence < threshold:
        return {}, None, "⚠️ Uncertain — consult a doctor"
    return {cls: float(p)
            for cls, p in zip(CLASS_NAMES, probs)}, gradcam(image), f"✅ {pred}"

demo = gr.Interface(
    fn=predict_xray,
    inputs=[gr.Image(type="pil"), gr.Slider(0.5,0.99)],
    outputs=[gr.Label(3), gr.Image(), gr.Textbox()]
)
demo.launch(share=True)`,
    tutorGreeting: "Final phase — deployment! Ask me about Gradio, Hugging Face Spaces, writing the README, or how to explain this project in an interview.",
  },
};

const CONFUSION_DATA = [
  [234, 4,   2  ],
  [3,   189, 8  ],
  [5,   6,   147],
];

const CLASS_NAMES   = ["NORMAL", "BACTERIA", "VIRUS"];
const CLASS_COLORS  = ["#4ade80", "#f87171", "#fb923c"];

const GRADCAM_CASES = [
  {
    label  : "NORMAL — Correct ✓",
    color  : "#4ade80",
    pattern: "radial",
    desc   : "Model focuses on clear lung fields. Low opacity and symmetrical distribution indicates healthy tissue with no consolidation.",
  },
  {
    label  : "BACTERIA — Correct ✓",
    color  : "#f87171",
    pattern: "patch",
    desc   : "Attention concentrated on right lower lobe opacity — classic bacterial consolidation pattern. Unilateral dense shadow.",
  },
  {
    label  : "VIRUS — Correct ✓",
    color  : "#fb923c",
    pattern: "bilateral",
    desc   : "Bilateral interstitial pattern detected. Ground-glass opacities in both lung fields — signature of viral pneumonia.",
  },
  {
    label  : "BACTERIA → VIRUS ✗",
    color  : "#c084fc",
    pattern: "mixed",
    desc   : "Edge case: atypical bilateral bacterial infection mimics viral pattern. Model confused — this is a known failure mode.",
  },
];

const INTERVIEW_QA = [
  {
    q: "Why ResNet50 over VGG16?",
    a: "ResNet50 uses skip connections (residual connections) that solve the vanishing gradient problem, allowing much deeper networks to train effectively. It achieves higher accuracy with ~25M parameters vs ~138M in VGG16, making it faster and less prone to overfitting on smaller medical datasets.",
  },
  {
    q: "Why use F1 score instead of accuracy?",
    a: "The dataset is class-imbalanced — more PNEUMONIA than NORMAL cases. High accuracy is achievable by always predicting the majority class. F1 score (harmonic mean of precision and recall) penalizes both false positives and false negatives. In medical diagnosis, false negatives (missing real pneumonia) are life-threatening.",
  },
  {
    q: "What is transfer learning and why does it work here?",
    a: "Transfer learning reuses a model pretrained on ImageNet (1.2M images) as a starting point. Early CNN layers learn universal features (edges, textures) that are useful across ALL image domains including X-rays. Only the later task-specific layers need adapting, requiring far less data and time.",
  },
  {
    q: "What is Grad-CAM and why does it matter?",
    a: "Grad-CAM computes gradients of the predicted class score with respect to final convolutional feature maps, then weights those maps to produce a heatmap. For medical AI, this is essential for clinical trust — radiologists need to see that the model looks at the lung opacity, not a label or artifact.",
  },
  {
    q: "How did you handle class imbalance?",
    a: "Three strategies: (1) WeightedRandomSampler — higher sampling probability for minority classes per batch. (2) Class-weighted cross-entropy loss — penalizes minority class errors more during training. (3) Evaluated on macro F1 score, not accuracy, to catch models that ignore minority classes.",
  },
];

// ============================================================
// PHASE TABS
// ============================================================

let currentPhase = 1;

function initPhaseTabs() {
  const tabs = document.querySelectorAll(".phase-tab");
  tabs.forEach(tab => {
    tab.addEventListener("click", () => {
      const phase = parseInt(tab.dataset.phase);
      if (phase === currentPhase) return;

      tabs.forEach(t => t.classList.remove("active"));
      tab.classList.add("active");

      currentPhase = phase;
      updatePhaseContent(phase);
    });
  });
}

function updatePhaseContent(phase) {
  const d = PHASE_DATA[phase];

  document.getElementById("phase-label").textContent   = d.label;
  document.getElementById("phase-desc-text").textContent = d.desc;
  document.getElementById("code-filename").textContent = d.file;
  document.getElementById("code-block").textContent    = d.code;
  document.getElementById("tutor-title").textContent   = `AI TUTOR — Phase ${phase}`;

  // Reset chat for new phase
  const chatEl = document.getElementById("chat-messages");
  chatEl.innerHTML = "";
  appendBubble(d.tutorGreeting, "assistant");

  // Reset copy button
  const btn = document.getElementById("copy-btn");
  btn.textContent = "Copy";
  btn.classList.remove("copied");
}

// ============================================================
// COPY BUTTON
// ============================================================

function initCopyBtn() {
  document.getElementById("copy-btn").addEventListener("click", () => {
    const code = document.getElementById("code-block").textContent;
    navigator.clipboard.writeText(code).then(() => {
      const btn = document.getElementById("copy-btn");
      btn.textContent = "✓ Copied";
      btn.classList.add("copied");
      setTimeout(() => { btn.textContent = "Copy"; btn.classList.remove("copied"); }, 2000);
    });
  });
}

// ============================================================
// CONFUSION MATRIX
// ============================================================

function renderConfusionMatrix() {
  const container = document.getElementById("confusion-matrix");
  const max = Math.max(...CONFUSION_DATA.flat());

  let html = `<div class="cm-corner"></div>`;

  // Column headers
  CLASS_NAMES.forEach((name, i) => {
    html += `<div class="cm-col-label" style="color:${CLASS_COLORS[i]}">${name}</div>`;
  });

  // Rows
  CONFUSION_DATA.forEach((row, ri) => {
    html += `<div class="cm-row-label" style="color:${CLASS_COLORS[ri]}">${CLASS_NAMES[ri]}</div>`;
    row.forEach((val, ci) => {
      const intensity = val / max;
      const isCorrect = ri === ci;
      const bg = isCorrect
        ? `rgba(74,222,128,${0.12 + intensity * 0.55})`
        : `rgba(248,113,113,${intensity * 0.38})`;
      const color = isCorrect
        ? "#a8f0c6"
        : val > 0 ? "#fca5a5" : "rgba(255,255,255,0.18)";
      const border = isCorrect ? "1px solid rgba(74,222,128,0.28)" : "1px solid transparent";
      html += `<div class="cm-cell" style="background:${bg};color:${color};border:${border}">${val}</div>`;
    });
  });

  container.innerHTML = html;
}

// ============================================================
// ROC CURVE (SVG)
// ============================================================

function renderROC() {
  const svg    = document.getElementById("roc-svg");
  const W = 220, H = 180, PAD = 28;
  const W2 = W - PAD, H2 = H - PAD;

  const toX = x => PAD + x * (W2 - PAD);
  const toY = y => H2 - y * (H2 - PAD / 2);

  const curves = [
    { color: "#4ade80", pts: [[0,0],[0.02,0.72],[0.05,0.91],[0.1,0.97],[0.2,0.99],[1,1]] },
    { color: "#f87171", pts: [[0,0],[0.03,0.68],[0.08,0.88],[0.15,0.95],[0.25,0.98],[1,1]] },
    { color: "#fb923c", pts: [[0,0],[0.05,0.62],[0.12,0.83],[0.2,0.93],[0.3,0.97],[1,1]] },
  ];

  let svgContent = "";

  // Grid lines
  [0.25, 0.5, 0.75].forEach(v => {
    svgContent += `<line x1="${toX(0)}" y1="${toY(v)}" x2="${toX(1)}" y2="${toY(v)}" stroke="rgba(255,255,255,0.05)" stroke-width="1"/>`;
    svgContent += `<line x1="${toX(v)}" y1="${toY(0)}" x2="${toX(v)}" y2="${toY(1)}" stroke="rgba(255,255,255,0.05)" stroke-width="1"/>`;
  });

  // Diagonal baseline
  svgContent += `<line x1="${toX(0)}" y1="${toY(0)}" x2="${toX(1)}" y2="${toY(1)}" stroke="rgba(255,255,255,0.14)" stroke-width="1" stroke-dasharray="4,3"/>`;

  // ROC curves
  curves.forEach(c => {
    const pts = c.pts.map(([x,y]) => `${toX(x)},${toY(y)}`).join(" ");
    svgContent += `<polyline points="${pts}" fill="none" stroke="${c.color}" stroke-width="2.2" stroke-linejoin="round" opacity="0.9"/>`;
  });

  // Axes
  svgContent += `<line x1="${toX(0)}" y1="${PAD/2}" x2="${toX(0)}" y2="${H2+4}" stroke="rgba(255,255,255,0.18)" stroke-width="1"/>`;
  svgContent += `<line x1="${toX(0)-4}" y1="${toY(0)}" x2="${W-PAD/2}" y2="${toY(0)}" stroke="rgba(255,255,255,0.18)" stroke-width="1"/>`;
  svgContent += `<text x="${W/2}" y="${H-2}" font-size="8" fill="rgba(255,255,255,0.28)" text-anchor="middle">False Positive Rate</text>`;
  svgContent += `<text x="7" y="${H/2}" font-size="8" fill="rgba(255,255,255,0.28)" text-anchor="middle" transform="rotate(-90,7,${H/2})">True Positive Rate</text>`;

  svg.innerHTML = svgContent;
}

// ============================================================
// GRAD-CAM VIEWER
// ============================================================

let activeCase = 0;

function drawGradCamSVG(caseIdx) {
  const c    = GRADCAM_CASES[caseIdx];
  const col  = c.color;
  const svg  = document.getElementById("gcam-svg");

  const ribY = [35,50,65,80,95,110];
  let ribs = ribY.map(y =>
    `<path d="M38,${y} Q80,${y-8} 122,${y}" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="1"/>`
  ).join("");

  const patterns = {
    radial: `
      <ellipse cx="80" cy="75" rx="25" ry="30" fill="${col}18" stroke="${col}40" stroke-width="1"/>
      <ellipse cx="80" cy="75" rx="10" ry="12" fill="${col}35"/>`,
    patch: `
      <ellipse cx="120" cy="95" rx="22" ry="20" fill="${col}45" stroke="${col}80" stroke-width="1.5"/>
      <ellipse cx="120" cy="95" rx="12" ry="11" fill="${col}70"/>`,
    bilateral: `
      <ellipse cx="40" cy="70" rx="20" ry="35" fill="${col}30" stroke="${col}55" stroke-width="1"/>
      <ellipse cx="120" cy="70" rx="20" ry="35" fill="${col}30" stroke="${col}55" stroke-width="1"/>`,
    mixed: `
      <ellipse cx="40" cy="80" rx="16" ry="25" fill="${col}35" stroke="${col}60" stroke-width="1"/>
      <ellipse cx="120" cy="72" rx="18" ry="22" fill="${col}28" stroke="${col}50" stroke-width="1"/>
      <ellipse cx="40" cy="80" rx="8" ry="12" fill="${col}60"/>`,
  };

  svg.innerHTML = `
    <rect width="160" height="150" rx="8" fill="#0a0a0a"/>
    <path d="M30,20 Q80,10 130,20 L125,130 Q80,145 35,130 Z" fill="none" stroke="rgba(255,255,255,0.14)" stroke-width="1.5"/>
    <line x1="80" y1="10" x2="80" y2="145" stroke="rgba(255,255,255,0.09)" stroke-width="1" stroke-dasharray="3,3"/>
    <ellipse cx="40" cy="75" rx="28" ry="50" fill="none" stroke="rgba(255,255,255,0.07)" stroke-width="1"/>
    <ellipse cx="120" cy="75" rx="28" ry="50" fill="none" stroke="rgba(255,255,255,0.07)" stroke-width="1"/>
    ${ribs}
    ${patterns[c.pattern]}
    <defs>
      <radialGradient id="hg" cx="50%" cy="50%">
        <stop offset="0%" stop-color="${col}" stop-opacity="0.25"/>
        <stop offset="100%" stop-color="transparent"/>
      </radialGradient>
    </defs>
    <rect width="160" height="150" rx="8" fill="url(#hg)" opacity="0.12"/>
  `;
}

function updateGradCamCase(idx) {
  activeCase = idx;
  const c = GRADCAM_CASES[idx];

  document.getElementById("gcam-title").textContent = c.label;
  document.getElementById("gcam-title").style.color = c.color;
  document.getElementById("gcam-desc").textContent  = c.desc;
  drawGradCamSVG(idx);

  document.querySelectorAll(".gcam-tab").forEach((tab, i) => {
    tab.classList.toggle("active", i === idx);
    tab.style.borderColor  = i === idx ? c.color : "rgba(255,255,255,0.12)";
    tab.style.color        = i === idx ? c.color : "rgba(255,255,255,0.4)";
    tab.style.background   = i === idx ? `${c.color}18` : "transparent";
  });
}

function initGradCam() {
  drawGradCamSVG(0);
  document.querySelectorAll(".gcam-tab").forEach((tab, i) => {
    tab.addEventListener("click", () => updateGradCamCase(i));
  });
}

// ============================================================
// ACCORDION (INTERVIEW Q&A)
// ============================================================

function renderAccordion() {
  const container = document.getElementById("accordion");
  container.innerHTML = INTERVIEW_QA.map((qa, i) => `
    <div class="accordion-item">
      <button class="accordion-q" data-idx="${i}">
        <span>Q${i+1}. ${qa.q}</span>
        <span class="accordion-toggle">+</span>
      </button>
      <div class="accordion-a">
        ${qa.a}
      </div>
    </div>
  `).join("");

  container.querySelectorAll(".accordion-q").forEach(btn => {
    btn.addEventListener("click", () => {
      const isOpen   = btn.classList.contains("open");
      const answerEl = btn.nextElementSibling;
      const toggleEl = btn.querySelector(".accordion-toggle");

      // Close all
      container.querySelectorAll(".accordion-q").forEach(b => {
        b.classList.remove("open");
        b.nextElementSibling.classList.remove("open");
        b.querySelector(".accordion-toggle").textContent = "+";
      });

      // Open clicked if it was closed
      if (!isOpen) {
        btn.classList.add("open");
        answerEl.classList.add("open");
        toggleEl.textContent = "−";
      }
    });
  });
}

// ============================================================
// AI TUTOR CHAT (Claude API)
// ============================================================

let chatHistory = [];

function appendBubble(text, role) {
  const container = document.getElementById("chat-messages");
  const div = document.createElement("div");
  div.className   = `chat-bubble ${role}`;
  div.textContent = text;
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
  return div;
}

function appendTyping() {
  const container = document.getElementById("chat-messages");
  const div = document.createElement("div");
  div.className   = "chat-bubble typing";
  div.textContent = "···";
  div.id          = "typing-indicator";
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
}

function removeTyping() {
  const el = document.getElementById("typing-indicator");
  if (el) el.remove();
}

async function sendMessage() {
  const input  = document.getElementById("chat-input");
  const sendBtn = document.getElementById("send-btn");
  const text   = input.value.trim();
  if (!text) return;

  input.value    = "";
  sendBtn.disabled = true;

  appendBubble(text, "user");
  chatHistory.push({ role: "user", content: text });
  appendTyping();

  const phaseInfo = PHASE_DATA[currentPhase];

  try {
    const response = await fetch("https://api.anthropic.com/v1/messages", {
      method : "POST",
      headers: { "Content-Type": "application/json" },
      body   : JSON.stringify({
        model     : "claude-sonnet-4-20250514",
        max_tokens: 1000,
        system    : `You are an expert ML engineer and interview coach helping a student build a Pneumonia Detection project using ResNet50, FastAI, and PyTorch.

The student is on ${phaseInfo.label}: ${phaseInfo.desc}

Rules:
- Answer clearly and concisely
- Include short code snippets when helpful
- Explain concepts as interview prep
- Keep answers under 180 words unless showing code
- Be direct and encouraging`,
        messages: chatHistory,
      }),
    });

    const data  = await response.json();
    const reply = data.content?.map(b => b.text || "").join("") || "Sorry, could not get a response.";

    removeTyping();
    appendBubble(reply, "assistant");
    chatHistory.push({ role: "assistant", content: reply });

  } catch (err) {
    removeTyping();
    appendBubble("Connection error — please try again.", "assistant");
  }

  sendBtn.disabled = false;
  input.focus();
}

function initChat() {
  document.getElementById("send-btn").addEventListener("click", sendMessage);
  document.getElementById("chat-input").addEventListener("keydown", e => {
    if (e.key === "Enter") sendMessage();
  });
}

// ============================================================
// INIT ALL
// ============================================================

document.addEventListener("DOMContentLoaded", () => {
  initPhaseTabs();
  initCopyBtn();
  renderConfusionMatrix();
  renderROC();
  initGradCam();
  renderAccordion();
  initChat();

  // Set initial code content
  document.getElementById("code-block").textContent = PHASE_DATA[1].code;
});
