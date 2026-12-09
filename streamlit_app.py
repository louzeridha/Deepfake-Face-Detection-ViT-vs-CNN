import base64
import io
import os
import time
import urllib.request
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torchvision import transforms
from model_defs import CustomCNN, DeiTClassifier

# ==============================================================================
# 1. إعدادات الصفحة وإخفاء هوامش Streamlit الافتراضية لتظهر الواجهة ملء الشاشة
# ==============================================================================
st.set_page_config(
    page_title="DeepShield AI | Deepfake Face Forensics & Model Arena",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    #MainMenu, header, footer {visibility: hidden;}
    .stApp {
        background-color: #090D16;
        color: #F8FAFC;
    }
    .block-container {
        padding-top: 0.6rem !important;
        padding-bottom: 0rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        max-width: 100% !important;
    }
    div[data-testid="stVerticalBlock"] > div {
        gap: 0.4rem;
    }
    /* تنسيق شريط التحكم العلوي ليطابق هوية DeepShield AI */
    .control-bar-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.78rem;
        font-weight: 600;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ==============================================================================
# 2. محرك التفسير البصري الحقيقي (Pure PyTorch Grad-CAM) وأدوات الترميز
# ==============================================================================
class PurePyTorchGradCAM:
    def __init__(self, model, target_layer, is_vit=False):
        self.model = model
        self.is_vit = is_vit
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self.activations = out.detach()

    def _save_grad(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def _to_spatial(self, t):
        tokens = t[:, 1:, :]
        b, n, c = tokens.shape
        g = int(n ** 0.5)
        return tokens.reshape(b, g, g, c).permute(0, 3, 1, 2)

    def __call__(self, input_tensor):
        self.model.eval()
        self.model.zero_grad()
        t0 = time.perf_counter()
        logits = self.model(input_tensor)
        prob_real = torch.sigmoid(logits).item()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        score = -logits.sum() if prob_real < 0.5 else logits.sum()
        score.backward()

        acts = self._to_spatial(self.activations) if self.is_vit else self.activations
        grads = self._to_spatial(self.gradients) if self.is_vit else self.gradients

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, prob_real, infer_ms


def blend_heatmap(rgb_float: np.ndarray, cam_mask: np.ndarray, alpha: float = 0.48) -> Image.Image:
    heatmap = plt.get_cmap("jet")(cam_mask)[..., :3].astype(np.float32)
    blended = np.clip(rgb_float * (1.0 - alpha) + heatmap * alpha, 0.0, 1.0)
    return Image.fromarray((blended * 255).astype(np.uint8))


def pil_to_base64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def file_to_base64(path: str) -> str:
    if os.path.exists(path):
        with open(path, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode("utf-8")
    return ""


# ==============================================================================
# 3. تحميل النماذج وكاشف الوجوه واستخراج عينات حقيقية من مجلد assets
# ==============================================================================
@st.cache_resource
def load_models():
    cnn = CustomCNN(dropout_rate=0.3).to(DEVICE)
    cnn.load_state_dict(torch.load("weights/custom_cnn_best.pth", map_location=DEVICE))
    cnn.eval()

    deit = DeiTClassifier(pretrained=False, drop_rate=0.2).to(DEVICE)
    deit.load_state_dict(torch.load("weights/deit_tiny_best.pth", map_location=DEVICE))
    deit.eval()

    last_conv = [m for m in cnn.modules() if isinstance(m, nn.Conv2d)][-1]
    cam_cnn = PurePyTorchGradCAM(cnn, last_conv, is_vit=False)
    cam_deit = PurePyTorchGradCAM(deit, deit.model.blocks[-1].norm1, is_vit=True)
    return cnn, deit, cam_cnn, cam_deit


@st.cache_resource
def load_face_detector():
    try:
        import cv2
        if hasattr(cv2, "CascadeClassifier"):
            xml_path = getattr(getattr(cv2, "data", None), "haarcascades", "") + "haarcascade_frontalface_default.xml"
            if not os.path.exists(xml_path):
                xml_path = "/tmp/haarcascade_frontalface_default.xml"
                if not os.path.exists(xml_path):
                    urllib.request.urlretrieve(
                        "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml",
                        xml_path,
                    )
            cascade = cv2.CascadeClassifier(xml_path)
            if not cascade.empty():
                return cv2, cascade
    except Exception:
        pass
    return None, None


cnn_model, deit_model, ui_cnn_cam, ui_deit_cam = load_models()
cv2_mod, face_cascade = load_face_detector()


@st.cache_resource
def extract_curated_samples():
    """استخراج 3 عينات وجوه حقيقية من لوحة assets/dataset_samples.png للاختبار الفوري."""
    samples = {}
    grid_path = "assets/dataset_samples.png"
    if os.path.exists(grid_path):
        grid_img = Image.open(grid_path).convert("RGB")
        w, h = grid_img.size
        # الصف العلوي (0..h/2) صور StyleGAN المزيفة، الصف السفلي (h/2..h) صور FFHQ الحقيقية
        coords = {
            "Sample #1: Authentic FFHQ (Real)": (int(w * 0.05), int(h * 0.54), int(w * 0.26), int(h * 0.94)),
            "Sample #2: StyleGAN Swap (Fake)": (int(w * 0.05), int(h * 0.12), int(w * 0.26), int(h * 0.50)),
            "Sample #3: StyleGAN Hard Case (Fake)": (int(w * 0.52), int(h * 0.12), int(w * 0.73), int(h * 0.50)),
        }
        for label, box in coords.items():
            crop = grid_img.crop(box)
            if cv2_mod is not None and face_cascade is not None:
                arr = np.array(crop)
                gray = cv2_mod.cvtColor(arr, cv2_mod.COLOR_RGB2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(40, 40))
                if len(faces) > 0:
                    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                    pad = int(fw * 0.22)
                    x1, y1 = max(0, x - pad), max(0, y - pad)
                    x2, y2 = min(arr.shape[1], x + fw + pad), min(arr.shape[0], y + fh + pad)
                    crop = Image.fromarray(arr[y1:y2, x1:x2])
            samples[label] = crop.resize((224, 224))
    else:
        for label in [
            "Sample #1: Authentic FFHQ (Real)",
            "Sample #2: StyleGAN Swap (Fake)",
            "Sample #3: StyleGAN Hard Case (Fake)",
        ]:
            samples[label] = Image.new("RGB", (224, 224), color=(24, 34, 52))
    return samples


curated_samples = extract_curated_samples()


def detect_and_crop_face(pil_img: Image.Image, margin: float = 0.25) -> Image.Image:
    rgb_pil = pil_img.convert("RGB")
    img_np = np.array(rgb_pil)
    if cv2_mod is not None and face_cascade is not None:
        gray = cv2_mod.cvtColor(img_np, cv2_mod.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            pad_w, pad_h = int(w * margin), int(h * margin)
            x1, y1 = max(0, x - pad_w), max(0, y - pad_h)
            x2, y2 = min(img_np.shape[1], x + w + pad_w), min(img_np.shape[0], y + h + pad_h)
            return Image.fromarray(img_np[y1:y2, x1:x2]).resize((224, 224))

    w_img, h_img = rgb_pil.size
    side = min(w_img, h_img)
    left, top = (w_img - side) // 2, (h_img - side) // 2
    return rgb_pil.crop((left, top, left + side, top + side)).resize((224, 224))


def apply_degradation(pil_img: Image.Image, jpeg_quality: int, blur_radius: float) -> Image.Image:
    img = pil_img
    if jpeg_quality < 100:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    if blur_radius > 0.0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return img


# ==============================================================================
# 4. شريط التحكم المدمج (رفع صورة / اختيار عينة + محاكي التشويه الحقيقي)
# ==============================================================================
with st.container():
    c1, c2, c3, c4, c5 = st.columns([2.2, 2.2, 1.6, 1.6, 1.1])
    with c1:
        selected_preset = st.selectbox(
            "Curated Dataset Case",
            list(curated_samples.keys()),
            index=1,
        )
    with c2:
        uploaded_file = st.file_uploader(
            "Or Upload Custom Face Image",
            type=["jpg", "jpeg", "png", "webp"],
        )
    with c3:
        jpeg_quality = st.slider("JPEG Quality (%)", min_value=25, max_value=100, value=100, step=5)
    with c4:
        blur_radius = st.slider("Gaussian Blur (σ)", min_value=0.0, max_value=4.0, value=0.0, step=0.5)
    with c5:
        auto_crop = st.toggle("Auto-Crop Face", value=True)


# ==============================================================================
# 5. تنفيذ الاستدلال الفعلي وحساب خرائط Grad-CAM الحقيقية
# ==============================================================================
if uploaded_file is not None:
    raw_pil = Image.open(uploaded_file)
    base_face = detect_and_crop_face(raw_pil) if auto_crop else raw_pil.convert("RGB").resize((224, 224))
    active_badge = f"Uploaded: {uploaded_file.name[:22]}"
else:
    base_face = curated_samples[selected_preset]
    active_badge = selected_preset

degraded_face = apply_degradation(base_face, jpeg_quality, blur_radius)
rgb_float = np.float32(degraded_face) / 255.0
tensor_in = eval_transform(degraded_face).unsqueeze(0).to(DEVICE)

cam_cnn_mask, p_real_cnn, cnn_ms = ui_cnn_cam(tensor_in)
cam_deit_mask, p_real_deit, vit_ms = ui_deit_cam(tensor_in)

cnn_fake_prob = round((1.0 - p_real_cnn) * 100.0, 1)
vit_fake_prob = round((1.0 - p_real_deit) * 100.0, 1)

cnn_is_fake = cnn_fake_prob >= 50.0
vit_is_fake = vit_fake_prob >= 50.0

input_b64 = pil_to_base64(degraded_face)
cnn_cam_b64 = pil_to_base64(blend_heatmap(rgb_float, cam_cnn_mask, alpha=0.48))
vit_cam_b64 = pil_to_base64(blend_heatmap(rgb_float, cam_deit_mask, alpha=0.48))

# بناء نصوص وحالات الواجهة ديناميكياً من المخرجات الحقيقية
models_agree = (cnn_is_fake == vit_is_fake)
if models_agree:
    consensus_banner_cls = "glass-card rounded-2xl p-4 border-l-4 border-l-emerald-500 flex flex-col sm:flex-row sm:items-center justify-between gap-3 transition-all"
    consensus_icon_wrap = "w-10 h-10 rounded-xl bg-emerald-500/15 text-emerald-400 flex items-center justify-center shrink-0"
    consensus_icon_name = "check-circle-2"
    consensus_title = (
        "Model Consensus: Both Architectures Detect Manipulation"
        if vit_is_fake
        else "Model Consensus: Both Architectures Verify Authenticity"
    )
    consensus_tag_cls = "text-[11px] font-mono px-2 py-0.5 rounded-md bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
    consensus_tag_txt = "AGREEMENT • ALIGNED"
    consensus_desc = f"Custom CNN ({cnn_fake_prob}% Fake) and DeiT-Tiny ({vit_fake_prob}% Fake) reached the exact same forensic conclusion."
else:
    consensus_banner_cls = "glass-card rounded-2xl p-4 border-l-4 border-l-amber-500 flex flex-col sm:flex-row sm:items-center justify-between gap-3 transition-all"
    consensus_icon_wrap = "w-10 h-10 rounded-xl bg-amber-500/15 text-amber-400 flex items-center justify-center shrink-0"
    consensus_icon_name = "alert-triangle"
    consensus_title = "Architectural Divergence Detected Between CNN & ViT"
    consensus_tag_cls = "text-[11px] font-mono px-2 py-0.5 rounded-md bg-amber-500/15 text-amber-300 border border-amber-500/30"
    consensus_tag_txt = "DISAGREEMENT • ViT RECOMMENDED"
    consensus_desc = (
        f"Custom CNN ({'FAKE' if cnn_is_fake else 'REAL'} {cnn_fake_prob}%) diverged from "
        f"DeiT-Tiny ({'FAKE' if vit_is_fake else 'REAL'} {vit_fake_prob}%). DeiT-Tiny (99.96% Test AUC) is recommended."
    )

is_degraded = (jpeg_quality < 85 or blur_radius > 0.5)
cnn_note = (
    f"Degradation Alert: Convolutional filters stressed by JPEG {jpeg_quality}% / Blur {blur_radius:.1f}px."
    if is_degraded
    else (
        "Local convolutional filters flagged high-frequency texture anomalies in facial regions."
        if cnn_is_fake
        else "Local skin texture and natural sensor noise profile appear consistent."
    )
)
vit_note = (
    f"Resilient Self-Attention: Global patch tokens preserved structural consistency under JPEG {jpeg_quality}% / Blur {blur_radius:.1f}px."
    if is_degraded
    else (
        "Multi-head self-attention detected global geometric and ocular reflection inconsistencies."
        if vit_is_fake
        else "Global facial proportions, symmetry, and lighting gradients are fully coherent."
    )
)


# ==============================================================================
# 6. قالب واجهة DeepShield AI الكامل (HTML + Tailwind + Lucide + JS)
# ==============================================================================
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DeepShield AI | Deepfake Face Forensics & Model Arena</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
  <script src="https://unpkg.com/lucide@latest"></script>

  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          fontFamily: {
            sans: ['Inter', 'sans-serif'],
            mono: ['JetBrains Mono', 'monospace'],
          },
          colors: {
            obsidian: '#090D16',
            panel: '#111827',
            card: '#161F33',
            borderDark: '#1E293B',
            cyberCyan: '#06B6D4',
            cyberIndigo: '#6366F1',
          }
        }
      }
    }
  </script>

  <style>
    body {
      background-color: #090D16;
      color: #F8FAFC;
      overflow-x: hidden;
    }
    .glass-card {
      background: rgba(17, 24, 39, 0.78);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border: 1px solid rgba(51, 65, 85, 0.55);
    }
    .cyber-grid-bg {
      background-image:
        linear-gradient(to right, rgba(6, 182, 212, 0.04) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(6, 182, 212, 0.04) 1px, transparent 1px);
      background-size: 36px 36px;
    }
    @keyframes scanLaser {
      0% { top: 0%; opacity: 0; }
      10% { opacity: 1; }
      90% { opacity: 1; }
      100% { top: 100%; opacity: 0; }
    }
    .scan-beam {
      position: absolute;
      left: 0;
      right: 0;
      height: 3px;
      background: linear-gradient(90deg, transparent, #06B6D4, #38BDF8, #06B6D4, transparent);
      box-shadow: 0 0 18px 4px rgba(6, 182, 212, 0.75);
      z-index: 30;
      pointer-events: none;
      animation: scanLaser 1.4s ease-in-out infinite;
    }
  </style>
</head>
<body class="cyber-grid-bg min-h-screen flex flex-col selection:bg-cyan-500/30 selection:text-cyan-200">

  <div id="toast-container" class="fixed bottom-5 right-5 z-50 flex flex-col gap-2 pointer-events-none"></div>

  <!-- Top Navigation Bar -->
  <header class="sticky top-0 z-40 glass-card border-b border-slate-800/80 rounded-2xl mx-2 mt-1">
    <div class="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
      <div class="flex items-center gap-3">
        <div class="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
          <i data-lucide="shield-check" class="w-5 h-5 text-white"></i>
        </div>
        <div>
          <div class="flex items-center gap-2">
            <span class="font-bold text-lg tracking-tight text-white">DeepShield<span class="text-cyan-400">AI</span></span>
            <span class="hidden sm:inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-cyan-500/10 text-cyan-400 border border-cyan-500/30">
              v2.4 FORENSIC
            </span>
          </div>
          <p class="text-[11px] text-slate-400 hidden md:block">Dual-Architecture Deepfake Detection Studio • Ridha Louze</p>
        </div>
      </div>

      <!-- Navigation Tabs -->
      <nav class="flex items-center bg-slate-900/90 p-1 rounded-xl border border-slate-800">
        <button onclick="switchTab('arena')" id="tab-arena" class="nav-tab flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-all bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm cursor-pointer">
          <i data-lucide="scan-face" class="w-4 h-4"></i>
          <span>Live Analysis</span>
        </button>
        <button onclick="switchTab('benchmarks')" id="tab-benchmarks" class="nav-tab flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium text-slate-400 hover:text-slate-200 transition-all border border-transparent cursor-pointer">
          <i data-lucide="bar-chart-3" class="w-4 h-4"></i>
          <span>Model Benchmarks</span>
        </button>
        <button onclick="switchTab('api')" id="tab-api" class="nav-tab flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium text-slate-400 hover:text-slate-200 transition-all border border-transparent cursor-pointer">
          <i data-lucide="terminal" class="w-4 h-4"></i>
          <span class="hidden sm:inline">API & Architecture</span>
          <span class="sm:hidden">API</span>
        </button>
      </nav>

      <!-- Status Pill -->
      <div class="hidden lg:flex items-center gap-3">
        <div class="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-900/90 border border-slate-800 text-xs font-mono text-slate-300">
          <span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
          <span>PyTorch Engine: Online</span>
        </div>
      </div>
    </div>
  </header>

  <!-- Main Content -->
  <main class="flex-1 max-w-7xl w-full mx-auto px-3 sm:px-6 py-6">

    <!-- ==================== TAB 1: LIVE ANALYSIS ARENA ==================== -->
    <section id="view-arena" class="space-y-6">

      <!-- Top Hero Header -->
      <div class="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <div class="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/25 text-indigo-300 text-xs font-medium mb-2">
            <i data-lucide="cpu" class="w-3.5 h-3.5"></i>
            <span>Custom CNN vs. Vision Transformer (DeiT-Tiny) • 140k Dataset</span>
          </div>
          <h1 class="text-2xl sm:text-3xl font-bold tracking-tight text-white">
            Side-by-Side Deepfake Forensic Arena
          </h1>
          <p class="text-sm text-slate-400 mt-1 max-w-2xl">
            Live PyTorch inference with real-time Grad-CAM activation maps. Adjust JPEG compression or Gaussian blur in the top bar to stress-test architectural robustness.
          </p>
        </div>

        <div class="flex items-center gap-2.5 flex-wrap">
          <span class="text-xs font-mono px-3 py-2 rounded-xl bg-slate-900 text-cyan-300 border border-slate-800">
            __ACTIVE_SAMPLE_BADGE__
          </span>
          <span class="text-xs font-mono px-3 py-2 rounded-xl bg-slate-900 text-amber-300 border border-slate-800">
            JPEG: __JPEG_LABEL__ • Blur: __BLUR_LABEL__
          </span>
          <button onclick="triggerForensicScan()" class="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-600 hover:from-cyan-400 hover:to-indigo-500 text-white font-semibold text-xs sm:text-sm shadow-lg shadow-cyan-500/25 transition-all active:scale-[0.98] cursor-pointer">
            <i data-lucide="radar" class="w-4 h-4"></i>
            <span>Re-Run Scan Animation</span>
          </button>
        </div>
      </div>

      <!-- Consensus / Divergence Banner -->
      <div class="__CONSENSUS_BANNER_CLASS__">
        <div class="flex items-start sm:items-center gap-3">
          <div class="__CONSENSUS_ICON_WRAP_CLASS__">
            <i data-lucide="__CONSENSUS_ICON_NAME__" class="w-5 h-5"></i>
          </div>
          <div>
            <div class="flex items-center gap-2 flex-wrap">
              <h3 class="text-sm font-bold text-white">__CONSENSUS_TITLE__</h3>
              <span class="__CONSENSUS_TAG_CLASS__">__CONSENSUS_TAG_TEXT__</span>
            </div>
            <p class="text-xs text-slate-400 mt-0.5">__CONSENSUS_DESC__</p>
          </div>
        </div>
        <div class="flex items-center gap-2 shrink-0">
          <button onclick="toggleBothHeatmaps()" class="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-cyan-300 border border-slate-700 flex items-center gap-1.5 transition-colors cursor-pointer">
            <i data-lucide="flame" class="w-3.5 h-3.5"></i>
            <span>Toggle All Heatmaps</span>
          </button>
        </div>
      </div>

      <!-- ==================== SIDE-BY-SIDE COMPARISON ARENA ==================== -->
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">

        <!-- MODEL A: CUSTOM CNN -->
        <div class="glass-card rounded-2xl overflow-hidden border border-slate-800 flex flex-col">
          <div class="p-5 border-b border-slate-800/80 bg-slate-900/40 flex items-center justify-between gap-3">
            <div class="flex items-center gap-3">
              <div class="w-10 h-10 rounded-xl bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center text-indigo-400 font-mono font-bold text-sm">
                CNN
              </div>
              <div>
                <div class="flex items-center gap-2">
                  <h3 class="font-bold text-base text-white">Model A: Custom ConvNet</h3>
                  <span class="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">3-Block Conv2d</span>
                </div>
                <p class="text-xs text-slate-400">Local Spatial Texture & High-Frequency Filter Extractor</p>
              </div>
            </div>
            <div class="__CNN_VERDICT_CLASS__">__CNN_VERDICT_TEXT__</div>
          </div>

          <div class="p-5 space-y-5 flex-1 flex flex-col justify-between">
            <div class="relative aspect-[4/3] w-full rounded-xl overflow-hidden bg-slate-950 border border-slate-800">
              <div id="cnn-scan-beam" class="scan-beam hidden"></div>

              <!-- Real Preprocessed Face -->
              <img id="cnn-base-img" src="__INPUT_B64__" alt="Model A Input" class="w-full h-full object-contain bg-slate-950" />

              <!-- Real PyTorch Grad-CAM Overlay -->
              <img id="cnn-cam-img" src="__CNN_HEATMAP_B64__" alt="CNN Grad-CAM" class="absolute inset-0 w-full h-full object-contain bg-slate-950 transition-opacity duration-300 opacity-100" />

              <!-- Bounding Box HUD -->
              <svg class="absolute inset-0 w-full h-full pointer-events-none" viewBox="0 0 400 300">
                <rect x="95" y="25" width="210" height="250" rx="14" fill="none" stroke="#06B6D4" stroke-width="1.4" stroke-dasharray="6 4" opacity="0.65" />
                <text x="102" y="19" fill="#06B6D4" font-family="JetBrains Mono" font-size="10">ROI_FACE [224x224]</text>
              </svg>

              <div class="absolute top-3 left-3">
                <span class="px-2.5 py-1 rounded-lg bg-slate-950/85 backdrop-blur-md border border-slate-800 text-[11px] font-mono text-slate-200">
                  Grad-CAM: <span class="text-indigo-400">features.conv3</span>
                </span>
              </div>

              <button onclick="toggleHeatmap('cnn')" id="cnn-heatmap-btn" class="absolute bottom-3 right-3 px-3 py-1.5 rounded-lg bg-slate-950/90 hover:bg-slate-900 backdrop-blur-md border border-cyan-500/40 text-xs font-medium text-cyan-300 flex items-center gap-1.5 shadow-lg transition-all cursor-pointer">
                <i data-lucide="eye" class="w-3.5 h-3.5"></i>
                <span>Grad-CAM: ON</span>
              </button>
            </div>

            <div class="space-y-4">
              <div>
                <div class="flex justify-between items-end mb-1.5">
                  <span class="text-xs font-medium text-slate-400">Manipulation Probability (Fake Score)</span>
                  <span class="__CNN_SCORE_CLASS__">__CNN_SCORE_TEXT__</span>
                </div>
                <div class="w-full h-3 rounded-full bg-slate-900 border border-slate-800 overflow-hidden p-0.5">
                  <div class="__CNN_BAR_CLASS__" style="width: __CNN_BAR_WIDTH__%"></div>
                </div>
              </div>

              <div class="grid grid-cols-3 gap-2.5 pt-1">
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] font-mono uppercase text-slate-500">Inference Time</p>
                  <p class="text-sm font-mono font-semibold text-emerald-400 mt-0.5">__CNN_LATENCY__ ms</p>
                </div>
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] font-mono uppercase text-slate-500">Test ROC-AUC</p>
                  <p class="text-sm font-mono font-semibold text-slate-200 mt-0.5">81.97%</p>
                </div>
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] font-mono uppercase text-slate-500">Noise Sensitivity</p>
                  <p class="text-sm font-mono font-semibold text-amber-400 mt-0.5">High</p>
                </div>
              </div>

              <div class="p-3 rounded-xl bg-slate-900/60 border border-slate-800/80 text-xs text-slate-300 flex items-start gap-2.5">
                <i data-lucide="info" class="w-4 h-4 text-indigo-400 shrink-0 mt-0.5"></i>
                <p>__CNN_NOTE__</p>
              </div>
            </div>
          </div>
        </div>

        <!-- MODEL B: VISION TRANSFORMER (DeiT-Tiny) -->
        <div class="glass-card rounded-2xl overflow-hidden border border-cyan-500/30 flex flex-col shadow-lg shadow-cyan-950/20">
          <div class="p-5 border-b border-slate-800/80 bg-slate-900/40 flex items-center justify-between gap-3">
            <div class="flex items-center gap-3">
              <div class="w-10 h-10 rounded-xl bg-cyan-500/15 border border-cyan-500/30 flex items-center justify-center text-cyan-400 font-mono font-bold text-sm">
                ViT
              </div>
              <div>
                <div class="flex items-center gap-2">
                  <h3 class="font-bold text-base text-white">Model B: DeiT-Tiny</h3>
                  <span class="text-[10px] font-mono px-2 py-0.5 rounded bg-cyan-500/10 text-cyan-300 border border-cyan-500/30">Patch-16 Self-Attention</span>
                </div>
                <p class="text-xs text-slate-400">Global Multi-Head Self-Attention & Structural Consistency</p>
              </div>
            </div>
            <div class="__VIT_VERDICT_CLASS__">__VIT_VERDICT_TEXT__</div>
          </div>

          <div class="p-5 space-y-5 flex-1 flex flex-col justify-between">
            <div class="relative aspect-[4/3] w-full rounded-xl overflow-hidden bg-slate-950 border border-slate-800">
              <div id="vit-scan-beam" class="scan-beam hidden"></div>

              <!-- Real Preprocessed Face -->
              <img id="vit-base-img" src="__INPUT_B64__" alt="Model B Input" class="w-full h-full object-contain bg-slate-950" />

              <!-- Real PyTorch ViT Grad-CAM Overlay -->
              <img id="vit-cam-img" src="__VIT_HEATMAP_B64__" alt="ViT Grad-CAM" class="absolute inset-0 w-full h-full object-contain bg-slate-950 transition-opacity duration-300 opacity-100" />

              <!-- Patch Grid HUD -->
              <svg class="absolute inset-0 w-full h-full pointer-events-none" viewBox="0 0 400 300">
                <rect x="95" y="25" width="210" height="250" rx="14" fill="none" stroke="#38BDF8" stroke-width="1.4" opacity="0.7" />
                <text x="102" y="19" fill="#38BDF8" font-family="JetBrains Mono" font-size="10">ATTN_TOKENS [14x14 PATCHES]</text>
              </svg>

              <div class="absolute top-3 left-3">
                <span class="px-2.5 py-1 rounded-lg bg-slate-950/85 backdrop-blur-md border border-slate-800 text-[11px] font-mono text-slate-200">
                  Grad-CAM: <span class="text-cyan-400">blocks[-1].norm1</span>
                </span>
              </div>

              <button onclick="toggleHeatmap('vit')" id="vit-heatmap-btn" class="absolute bottom-3 right-3 px-3 py-1.5 rounded-lg bg-slate-950/90 hover:bg-slate-900 backdrop-blur-md border border-cyan-500/40 text-xs font-medium text-cyan-300 flex items-center gap-1.5 shadow-lg transition-all cursor-pointer">
                <i data-lucide="eye" class="w-3.5 h-3.5"></i>
                <span>Attention Map: ON</span>
              </button>
            </div>

            <div class="space-y-4">
              <div>
                <div class="flex justify-between items-end mb-1.5">
                  <span class="text-xs font-medium text-slate-400">Manipulation Probability (Fake Score)</span>
                  <span class="__VIT_SCORE_CLASS__">__VIT_SCORE_TEXT__</span>
                </div>
                <div class="w-full h-3 rounded-full bg-slate-900 border border-slate-800 overflow-hidden p-0.5">
                  <div class="__VIT_BAR_CLASS__" style="width: __VIT_BAR_WIDTH__%"></div>
                </div>
              </div>

              <div class="grid grid-cols-3 gap-2.5 pt-1">
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] font-mono uppercase text-slate-500">Inference Time</p>
                  <p class="text-sm font-mono font-semibold text-cyan-400 mt-0.5">__VIT_LATENCY__ ms</p>
                </div>
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] font-mono uppercase text-slate-500">Test ROC-AUC</p>
                  <p class="text-sm font-mono font-semibold text-emerald-400 mt-0.5">99.96%</p>
                </div>
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] font-mono uppercase text-slate-500">Robustness</p>
                  <p class="text-sm font-mono font-semibold text-emerald-400 mt-0.5">Superior</p>
                </div>
              </div>

              <div class="p-3 rounded-xl bg-slate-900/60 border border-slate-800/80 text-xs text-slate-300 flex items-start gap-2.5">
                <i data-lucide="sparkles" class="w-4 h-4 text-cyan-400 shrink-0 mt-0.5"></i>
                <p>__VIT_NOTE__</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 2: MODEL BENCHMARKS ==================== -->
    <section id="view-benchmarks" class="hidden space-y-6">
      <div>
        <h1 class="text-2xl sm:text-3xl font-bold text-white">Quantitative Benchmark & Visual Diagnostics</h1>
        <p class="text-sm text-slate-400 mt-1">
          Evaluated on 20,000 unseen test faces (10k FFHQ Real + 10k StyleGAN Fake) from the 140k Real & Fake Faces dataset.
        </p>
      </div>

      <!-- KPI Summary Cards -->
      <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div class="glass-card rounded-2xl p-4">
          <p class="text-xs font-mono text-slate-400">Test ROC-AUC (DeiT-Tiny)</p>
          <p class="text-2xl font-bold font-mono text-cyan-400 mt-1">99.96%</p>
          <p class="text-xs text-emerald-400 mt-1">+17.99% over Custom CNN</p>
        </div>
        <div class="glass-card rounded-2xl p-4">
          <p class="text-xs font-mono text-slate-400">Test Accuracy (DeiT-Tiny)</p>
          <p class="text-2xl font-bold font-mono text-emerald-400 mt-1">98.88%</p>
          <p class="text-xs text-slate-400 mt-1">Custom CNN: 73.34%</p>
        </div>
        <div class="glass-card rounded-2xl p-4">
          <p class="text-xs font-mono text-slate-400">Recall / Sensitivity (ViT)</p>
          <p class="text-2xl font-bold font-mono text-indigo-400 mt-1">99.51%</p>
          <p class="text-xs text-slate-400 mt-1">Custom CNN: 66.90%</p>
        </div>
        <div class="glass-card rounded-2xl p-4">
          <p class="text-xs font-mono text-slate-400">F1-Score (DeiT-Tiny)</p>
          <p class="text-2xl font-bold font-mono text-slate-200 mt-1">98.89%</p>
          <p class="text-xs text-slate-400 mt-1">Custom CNN: 71.51%</p>
        </div>
      </div>

      <!-- Comparative Table -->
      <div class="glass-card rounded-2xl overflow-hidden">
        <div class="p-5 border-b border-slate-800 flex items-center justify-between">
          <h2 class="font-bold text-base text-white">Unseen Test Set Evaluation Matrix (20,000 Faces)</h2>
          <span class="text-xs font-mono text-slate-400">140k Real & Fake Faces</span>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-left border-collapse">
            <thead>
              <tr class="border-b border-slate-800 bg-slate-900/60 text-xs font-mono uppercase text-slate-400">
                <th class="py-3.5 px-5">Evaluation Metric</th>
                <th class="py-3.5 px-5 text-indigo-300">Model A: Custom CNN</th>
                <th class="py-3.5 px-5 text-cyan-300">Model B: DeiT-Tiny (ViT)</th>
                <th class="py-3.5 px-5">Architectural Insight</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-800/70 text-sm">
              <tr class="hover:bg-slate-800/30">
                <td class="py-3.5 px-5 font-medium text-slate-200">ROC-AUC Score</td>
                <td class="py-3.5 px-5 font-mono text-slate-300">81.97%</td>
                <td class="py-3.5 px-5 font-mono font-bold text-cyan-400">99.96%</td>
                <td class="py-3.5 px-5 text-xs text-slate-400">Near-perfect separability across all thresholds</td>
              </tr>
              <tr class="hover:bg-slate-800/30">
                <td class="py-3.5 px-5 font-medium text-slate-200">Classification Accuracy</td>
                <td class="py-3.5 px-5 font-mono text-slate-300">73.34%</td>
                <td class="py-3.5 px-5 font-mono font-bold text-cyan-400">98.88%</td>
                <td class="py-3.5 px-5 text-xs text-slate-400">Global patch attention captures facial structure</td>
              </tr>
              <tr class="hover:bg-slate-800/30">
                <td class="py-3.5 px-5 font-medium text-slate-200">Precision</td>
                <td class="py-3.5 px-5 font-mono text-slate-300">76.80%</td>
                <td class="py-3.5 px-5 font-mono font-bold text-emerald-400">98.27%</td>
                <td class="py-3.5 px-5 text-xs text-slate-400">Minimal false alarms on authentic FFHQ portraits</td>
              </tr>
              <tr class="hover:bg-slate-800/30">
                <td class="py-3.5 px-5 font-medium text-slate-200">Recall (Sensitivity)</td>
                <td class="py-3.5 px-5 font-mono text-amber-400">66.90%</td>
                <td class="py-3.5 px-5 font-mono font-bold text-emerald-400">99.51%</td>
                <td class="py-3.5 px-5 text-xs text-slate-400">Catches subtle StyleGAN synthesis artifacts</td>
              </tr>
              <tr class="hover:bg-slate-800/30">
                <td class="py-3.5 px-5 font-medium text-slate-200">F1-Score</td>
                <td class="py-3.5 px-5 font-mono text-slate-300">71.51%</td>
                <td class="py-3.5 px-5 font-mono font-bold text-cyan-400">98.89%</td>
                <td class="py-3.5 px-5 text-xs text-slate-400">Balanced precision-recall superiority</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- Real Diagnostic Plots from assets/ -->
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div class="glass-card rounded-2xl p-4 space-y-2">
          <h3 class="text-sm font-semibold text-slate-200">ROC Curve Comparison (20,000 Test Faces)</h3>
          <img src="__ROC_IMG_B64__" alt="ROC Curve" class="w-full rounded-xl border border-slate-800" />
        </div>
        <div class="glass-card rounded-2xl p-4 space-y-2">
          <h3 class="text-sm font-semibold text-slate-200">Confusion Matrices: Custom CNN vs. DeiT-Tiny</h3>
          <img src="__CM_IMG_B64__" alt="Confusion Matrices" class="w-full rounded-xl border border-slate-800" />
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div class="glass-card rounded-2xl p-4 space-y-2">
          <h3 class="text-sm font-semibold text-slate-200">2D FFT Spectral Fingerprinting (N=500 Faces)</h3>
          <img src="__FFT_IMG_B64__" alt="2D FFT Fingerprint" class="w-full rounded-xl border border-slate-800" />
        </div>
        <div class="glass-card rounded-2xl p-4 space-y-2">
          <h3 class="text-sm font-semibold text-slate-200">Custom DCGAN Adversarial Face Generation</h3>
          <img src="__DCGAN_IMG_B64__" alt="DCGAN Samples" class="w-full rounded-xl border border-slate-800" />
        </div>
      </div>

      <div class="glass-card rounded-2xl p-4 space-y-2">
        <h3 class="text-sm font-semibold text-slate-200">Explainable AI: Multi-Sample Grad-CAM Comparison</h3>
        <img src="__GRADCAM_GRID_B64__" alt="Grad-CAM Grid" class="w-full rounded-xl border border-slate-800" />
      </div>
    </section>

    <!-- ==================== TAB 3: API & ARCHITECTURE ==================== -->
    <section id="view-api" class="hidden space-y-6">
      <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 class="text-2xl sm:text-3xl font-bold text-white">Dual-Model Inference Pipeline & REST Specification</h1>
          <p class="text-sm text-slate-400 mt-1">
            Architecture overview and integration snippet for Custom CNN & DeiT-Tiny (`deit_tiny_patch16_224`).
          </p>
        </div>
        <button onclick="copyApiSnippet()" class="px-4 py-2.5 rounded-xl bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/30 text-xs font-semibold flex items-center gap-2 self-start cursor-pointer">
          <i data-lucide="copy" class="w-4 h-4"></i>
          <span>Copy Python / cURL Snippet</span>
        </button>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div class="glass-card rounded-2xl p-5 space-y-3">
          <div class="flex items-center justify-between">
            <span class="text-xs font-mono font-semibold text-cyan-400">PyTorch Inference Pipeline</span>
            <span class="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300">model_defs.py</span>
          </div>
          <pre id="api-curl-code" class="p-4 rounded-xl bg-slate-950 border border-slate-800 text-xs font-mono text-slate-300 overflow-x-auto leading-relaxed">import torch
from model_defs import CustomCNN, DeiTClassifier

cnn = CustomCNN(dropout_rate=0.3)
cnn.load_state_dict(torch.load("weights/custom_cnn_best.pth", map_location="cpu"))

vit = DeiTClassifier(pretrained=False, drop_rate=0.2)
vit.load_state_dict(torch.load("weights/deit_tiny_best.pth", map_location="cpu"))

# Forward pass on 224x224 normalized RGB face tensor
prob_real_vit = torch.sigmoid(vit(face_tensor)).item()</pre>
        </div>

        <div class="glass-card rounded-2xl p-5 space-y-3">
          <div class="flex items-center justify-between">
            <span class="text-xs font-mono font-semibold text-emerald-400">Live Diagnostic Telemetry Output</span>
            <span class="text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-300">application/json</span>
          </div>
          <pre class="p-4 rounded-xl bg-slate-950 border border-slate-800 text-xs font-mono text-slate-300 overflow-x-auto leading-relaxed">{
  "pipeline": "DeepShield-AI v2.4",
  "input_resolution": "224x224",
  "degradation": {
    "jpeg_quality": __JPEG_QUALITY_INT__,
    "gaussian_blur_sigma": __BLUR_FLOAT__
  },
  "models": {
    "custom_cnn": {
      "verdict": "__CNN_VERDICT_TEXT__",
      "fake_probability": __CNN_PROB_DEC__,
      "latency_ms": __CNN_LATENCY__
    },
    "deit_tiny_vit": {
      "verdict": "__VIT_VERDICT_TEXT__",
      "fake_probability": __VIT_PROB_DEC__,
      "latency_ms": __VIT_LATENCY__
    }
  }
}</pre>
        </div>
      </div>
    </section>

  </main>

  <footer class="border-t border-slate-800/80 py-5 mt-8">
    <div class="max-w-7xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-slate-500">
      <p>DeepShield AI • Engineered by Ridha Louze • Custom CNN vs. DeiT-Tiny Vision Transformer</p>
      <p class="font-mono">PyTorch • timm • OpenCV • PurePyTorchGradCAM</p>
    </div>
  </footer>

  <script>
    lucide.createIcons();

    let showCnnHeatmap = true;
    let showVitHeatmap = true;

    function showToast(message) {
      const container = document.getElementById('toast-container');
      const toast = document.createElement('div');
      toast.className = 'pointer-events-auto glass-card px-4 py-3 rounded-xl border border-cyan-500/50 text-cyan-300 text-xs font-medium shadow-xl flex items-center gap-2.5 transition-all duration-300';
      toast.innerHTML = `<i data-lucide="shield-check" class="w-4 h-4 shrink-0"></i><span>${message}</span>`;
      container.appendChild(toast);
      lucide.createIcons();
      setTimeout(() => {
        toast.style.opacity = '0';
        setTimeout(() => toast.remove(), 300);
      }, 2800);
    }

    function switchTab(tabName) {
      ['arena', 'benchmarks', 'api'].forEach(name => {
        const view = document.getElementById(`view-${name}`);
        const btn = document.getElementById(`tab-${name}`);
        if (name === tabName) {
          view.classList.remove('hidden');
          btn.className = 'nav-tab flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-all bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm cursor-pointer';
        } else {
          view.classList.add('hidden');
          btn.className = 'nav-tab flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium text-slate-400 hover:text-slate-200 transition-all border border-transparent cursor-pointer';
        }
      });
    }

    function updateHeatmapVisibility() {
      const cnnCam = document.getElementById('cnn-cam-img');
      const vitCam = document.getElementById('vit-cam-img');
      const cnnBtn = document.getElementById('cnn-heatmap-btn');
      const vitBtn = document.getElementById('vit-heatmap-btn');

      cnnCam.style.opacity = showCnnHeatmap ? '1' : '0';
      vitCam.style.opacity = showVitHeatmap ? '1' : '0';

      cnnBtn.innerHTML = `<i data-lucide="${showCnnHeatmap ? 'eye' : 'eye-off'}" class="w-3.5 h-3.5"></i><span>Grad-CAM: ${showCnnHeatmap ? 'ON' : 'OFF'}</span>`;
      vitBtn.innerHTML = `<i data-lucide="${showVitHeatmap ? 'eye' : 'eye-off'}" class="w-3.5 h-3.5"></i><span>Attention Map: ${showVitHeatmap ? 'ON' : 'OFF'}</span>`;
      lucide.createIcons();
    }

    function toggleHeatmap(model) {
      if (model === 'cnn') showCnnHeatmap = !showCnnHeatmap;
      else showVitHeatmap = !showVitHeatmap;
      updateHeatmapVisibility();
    }

    function toggleBothHeatmaps() {
      const target = !(showCnnHeatmap && showVitHeatmap);
      showCnnHeatmap = target;
      showVitHeatmap = target;
      updateHeatmapVisibility();
    }

    function triggerForensicScan() {
      const cnnBeam = document.getElementById('cnn-scan-beam');
      const vitBeam = document.getElementById('vit-scan-beam');
      cnnBeam.classList.remove('hidden');
      vitBeam.classList.remove('hidden');
      setTimeout(() => {
        cnnBeam.classList.add('hidden');
        vitBeam.classList.add('hidden');
      }, 1400);
    }

    function copyApiSnippet() {
      const code = document.getElementById('api-curl-code').innerText;
      navigator.clipboard.writeText(code);
      showToast('Python inference snippet copied to clipboard!');
    }
  </script>
</body>
</html>
"""

# حقن القيم الحقيقية والصور المشفرة في قالب HTML بأمان
replacements = {
    "__ACTIVE_SAMPLE_BADGE__": active_badge,
    "__JPEG_LABEL__": f"{jpeg_quality}%",
    "__BLUR_LABEL__": f"{blur_radius:.1f}px",
    "__JPEG_QUALITY_INT__": str(jpeg_quality),
    "__BLUR_FLOAT__": f"{blur_radius:.1f}",
    "__CONSENSUS_BANNER_CLASS__": consensus_banner_cls,
    "__CONSENSUS_ICON_WRAP_CLASS__": consensus_icon_wrap,
    "__CONSENSUS_ICON_NAME__": consensus_icon_name,
    "__CONSENSUS_TITLE__": consensus_title,
    "__CONSENSUS_TAG_CLASS__": consensus_tag_cls,
    "__CONSENSUS_TAG_TEXT__": consensus_tag_txt,
    "__CONSENSUS_DESC__": consensus_desc,
    "__INPUT_B64__": input_b64,
    "__CNN_HEATMAP_B64__": cnn_cam_b64,
    "__VIT_HEATMAP_B64__": vit_cam_b64,
    "__CNN_VERDICT_TEXT__": "FAKE" if cnn_is_fake else "REAL",
    "__CNN_VERDICT_CLASS__": (
        "px-3.5 py-1.5 rounded-xl font-mono font-bold text-xs tracking-wider bg-rose-500/15 text-rose-400 border border-rose-500/40"
        if cnn_is_fake
        else "px-3.5 py-1.5 rounded-xl font-mono font-bold text-xs tracking-wider bg-emerald-500/15 text-emerald-400 border border-emerald-500/40"
    ),
    "__CNN_SCORE_TEXT__": f"{cnn_fake_prob}%",
    "__CNN_PROB_DEC__": f"{cnn_fake_prob / 100.0:.4f}",
    "__CNN_SCORE_CLASS__": "text-lg font-mono font-bold text-rose-400" if cnn_is_fake else "text-lg font-mono font-bold text-emerald-400",
    "__CNN_BAR_WIDTH__": str(cnn_fake_prob),
    "__CNN_BAR_CLASS__": (
        "h-full rounded-full bg-gradient-to-r from-rose-600 to-rose-400 transition-all duration-500"
        if cnn_is_fake
        else "h-full rounded-full bg-gradient-to-r from-emerald-600 to-emerald-400 transition-all duration-500"
    ),
    "__CNN_LATENCY__": f"{cnn_ms:.1f}",
    "__CNN_NOTE__": cnn_note,
    "__VIT_VERDICT_TEXT__": "FAKE" if vit_is_fake else "REAL",
    "__VIT_VERDICT_CLASS__": (
        "px-3.5 py-1.5 rounded-xl font-mono font-bold text-xs tracking-wider bg-rose-500/15 text-rose-400 border border-rose-500/40"
        if vit_is_fake
        else "px-3.5 py-1.5 rounded-xl font-mono font-bold text-xs tracking-wider bg-emerald-500/15 text-emerald-400 border border-emerald-500/40"
    ),
    "__VIT_SCORE_TEXT__": f"{vit_fake_prob}%",
    "__VIT_PROB_DEC__": f"{vit_fake_prob / 100.0:.4f}",
    "__VIT_SCORE_CLASS__": "text-lg font-mono font-bold text-rose-400" if vit_is_fake else "text-lg font-mono font-bold text-emerald-400",
    "__VIT_BAR_WIDTH__": str(vit_fake_prob),
    "__VIT_BAR_CLASS__": (
        "h-full rounded-full bg-gradient-to-r from-rose-600 to-rose-400 transition-all duration-500"
        if vit_is_fake
        else "h-full rounded-full bg-gradient-to-r from-emerald-600 to-emerald-400 transition-all duration-500"
    ),
    "__VIT_LATENCY__": f"{vit_ms:.1f}",
    "__VIT_NOTE__": vit_note,
    "__ROC_IMG_B64__": file_to_base64("assets/roc_curve_comparison.png"),
    "__CM_IMG_B64__": file_to_base64("assets/confusion_matrices.png"),
    "__GRADCAM_GRID_B64__": file_to_base64("assets/gradcam_comparison.png"),
    "__FFT_IMG_B64__": file_to_base64("assets/gan_fft_fingerprint.png"),
    "__DCGAN_IMG_B64__": file_to_base64("assets/dcgan_generated_samples.png"),
}

final_html = HTML_TEMPLATE
for k, v in replacements.items():
    final_html = final_html.replace(k, v)

components.html(final_html, height=1380, scrolling=True)
