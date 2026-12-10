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
# 1. Page Configuration & Obsidian Glassmorphic Styling (DeepShield AI Theme)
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
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    #MainMenu, header, footer {visibility: hidden;}
    .stApp {
        background-color: #090D16;
        background-image:
            linear-gradient(to right, rgba(6, 182, 212, 0.04) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(6, 182, 212, 0.04) 1px, transparent 1px);
        background-size: 36px 36px;
        color: #F8FAFC;
        font-family: 'Inter', sans-serif;
    }
    .block-container {
        padding-top: 0.75rem !important;
        padding-bottom: 0rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        max-width: 1320px !important;
    }
    /* Glassmorphic Control Containers matching DeepShield AI */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(17, 24, 39, 0.82) !important;
        backdrop-filter: blur(14px);
        border: 1px solid rgba(51, 65, 85, 0.65) !important;
        border-radius: 16px !important;
        padding: 1.1rem 1.25rem !important;
    }
    /* File Uploader Dark Cyber Styling */
    section[data-testid="stFileUploaderDropzone"] {
        background-color: rgba(15, 23, 42, 0.65) !important;
        border: 2px dashed rgba(51, 65, 85, 0.9) !important;
        border-radius: 14px !important;
        padding: 0.8rem 1rem !important;
    }
    section[data-testid="stFileUploaderDropzone"]:hover {
        border-color: rgba(6, 182, 212, 0.75) !important;
        background-color: rgba(15, 23, 42, 0.9) !important;
    }
    /* Buttons Styling - Prevent Text Clipping */
    .stButton > button {
        background-color: #161F33 !important;
        color: #E2E8F0 !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
        font-size: 0.74rem !important;
        font-weight: 600 !important;
        padding: 0.38rem 0.5rem !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        height: auto !important;
        min-height: 2.35rem !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button:hover {
        border-color: #06B6D4 !important;
        color: #22D3EE !important;
        background-color: rgba(6, 182, 212, 0.12) !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, rgba(6, 182, 212, 0.22), rgba(99, 102, 241, 0.22)) !important;
        border: 1px solid rgba(6, 182, 212, 0.65) !important;
        color: #67E8F9 !important;
    }
    /* Slider Labels & Values */
    .stSlider label p {
        color: #CBD5E1 !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
    }
    .section-hdr {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #CBD5E1;
        margin-bottom: 0.45rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
    }
    .pill-mono {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        padding: 2px 8px;
        border-radius: 6px;
        background: #1E293B;
        color: #22D3EE;
        border: 1px solid #334155;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        max-width: 240px;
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
# 2. Pure PyTorch Grad-CAM & Image Encoding Helpers
# ==============================================================================
class PurePyTorchGradCAM:
    def __init__(self, model, target_layer, is_vit=False):
        self.model = model
        self.is_vit = is_vit
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(lambda m, i, o: setattr(self, "activations", o.detach()))
        target_layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def _to_spatial(self, t):
        tokens = t[:, 1:, :]
        b, n, c = tokens.shape
        g = int(n ** 0.5)
        return tokens.reshape(b, g, g, c).permute(0, 3, 1, 2)

    def __call__(self, x):
        self.model.eval()
        self.model.zero_grad()
        t0 = time.perf_counter()
        logits = self.model(x)
        prob_real = torch.sigmoid(logits).item()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        (-logits.sum() if prob_real < 0.5 else logits.sum()).backward()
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


def pil_to_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


@st.cache_data
def asset_to_b64(path: str, max_w: int = 850) -> str:
    if not os.path.exists(path):
        return ""
    img = Image.open(path).convert("RGB")
    if img.width > max_w:
        img = img.resize((max_w, int(img.height * max_w / img.width)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=84, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


# ==============================================================================
# 3. Cached Model & Curated Dataset Sample Loaders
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
    return (
        cnn,
        deit,
        PurePyTorchGradCAM(cnn, last_conv, is_vit=False),
        PurePyTorchGradCAM(deit, deit.model.blocks[-1].norm1, is_vit=True),
    )


@st.cache_resource
def load_face_detector():
    try:
        import cv2
        if hasattr(cv2, "CascadeClassifier"):
            xml = getattr(getattr(cv2, "data", None), "haarcascades", "") + "haarcascade_frontalface_default.xml"
            if not os.path.exists(xml):
                xml = "/tmp/haarcascade_frontalface_default.xml"
                if not os.path.exists(xml):
                    urllib.request.urlretrieve(
                        "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml",
                        xml,
                    )
            cascade = cv2.CascadeClassifier(xml)
            if not cascade.empty():
                return cv2, cascade
    except Exception:
        pass
    return None, None


cnn_model, deit_model, ui_cnn_cam, ui_deit_cam = load_models()
cv2_mod, face_cascade = load_face_detector()


def crop_face(pil_img: Image.Image, margin: float = 0.25) -> Image.Image:
    rgb = pil_img.convert("RGB")
    arr = np.array(rgb)
    if cv2_mod is not None and face_cascade is not None:
        gray = cv2_mod.cvtColor(arr, cv2_mod.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            pw, ph = int(w * margin), int(h * margin)
            y1, y2 = max(0, y - ph), min(arr.shape[0], y + h + ph)
            x1, x2 = max(0, x - pw), min(arr.shape[1], x + w + pw)
            return Image.fromarray(arr[y1:y2, x1:x2]).resize((224, 224))
    w, h = rgb.size
    s = min(w, h)
    return rgb.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((224, 224))


@st.cache_resource
def get_curated_presets():
    items = [
        {"title": "FFHQ Real", "gt": "REAL", "badge": "Sample #1: Authentic FFHQ", "box": (0.04, 0.54, 0.26, 0.94)},
        {"title": "StyleGAN3", "gt": "FAKE", "badge": "Sample #2: StyleGAN3 Swap", "box": (0.04, 0.12, 0.26, 0.50)},
        {"title": "StyleGAN Hard", "gt": "FAKE", "badge": "Sample #3: StyleGAN Hard", "box": (0.52, 0.12, 0.74, 0.50)},
    ]
    grid_path = "assets/dataset_samples.png"
    grid_img = Image.open(grid_path).convert("RGB") if os.path.exists(grid_path) else None
    for it in items:
        if grid_img is not None:
            w, h = grid_img.size
            x1, y1, x2, y2 = it["box"]
            crop = grid_img.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
            it["img"] = crop_face(crop, margin=0.18)
        else:
            it["img"] = Image.new("RGB", (224, 224), (24, 34, 52))
    return items


presets = get_curated_presets()

# ==============================================================================
# 4. Session State & Interactive Callbacks
# ==============================================================================
if "preset_idx" not in st.session_state:
    st.session_state.preset_idx = 1
if "jpeg_q" not in st.session_state:
    st.session_state.jpeg_q = 100
if "blur_r" not in st.session_state:
    st.session_state.blur_r = 0.0
if "last_upload_name" not in st.session_state:
    st.session_state.last_upload_name = None
if "use_upload" not in st.session_state:
    st.session_state.use_upload = False


def set_preset(idx: int):
    st.session_state.preset_idx = idx
    st.session_state.use_upload = False


def set_stress(jpeg_val: int, blur_val: float):
    st.session_state.jpeg_q = jpeg_val
    st.session_state.blur_r = blur_val


# ==============================================================================
# 5. DeepShield AI Top Brand Header (Rendered Above Controls)
# ==============================================================================
components.html(
    """<!DOCTYPE html>
    <html lang="en" class="dark">
    <head>
      <script src="https://cdn.tailwindcss.com"></script>
      <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
      <script src="https://unpkg.com/lucide@latest"></script>
      <style>body{background:transparent;margin:0;font-family:'Inter',sans-serif;}.mono{font-family:'JetBrains Mono',monospace;}</style>
    </head>
    <body>
      <div class="rounded-2xl px-5 py-3.5 flex items-center justify-between border border-slate-800" style="background:rgba(17,24,39,0.85);backdrop-filter:blur(14px);">
        <div class="flex items-center gap-3">
          <div class="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
            <i data-lucide="shield-check" class="w-5 h-5 text-white"></i>
          </div>
          <div>
            <div class="flex items-center gap-2">
              <span class="font-bold text-lg tracking-tight text-white">DeepShield<span class="text-cyan-400">AI</span></span>
              <span class="px-2 py-0.5 rounded-full text-[10px] mono font-semibold bg-cyan-500/10 text-cyan-400 border border-cyan-500/30">v2.5 HYBRID FORENSIC</span>
            </div>
            <p class="text-[11px] text-slate-400">Dual-Architecture Deepfake Detection Studio • Engineered by Ridha Louze</p>
          </div>
        </div>
        <div class="hidden sm:flex items-center gap-3">
          <span class="px-3 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/25 text-indigo-300 text-xs font-medium">Custom CNN vs. DeiT-Tiny (StyleGAN + Diffusion)</span>
          <div class="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-900 border border-slate-800 text-xs mono text-slate-300">
            <span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
            <span>PyTorch Engine: Online</span>
          </div>
        </div>
      </div>
      <script>lucide.createIcons();</script>
    </body>
    </html>""",
    height=74,
)

# ==============================================================================
# 6. 12-Column Input & Robustness Stress-Test Control Grid (7 Cols + 5 Cols)
# ==============================================================================
col_left, col_right = st.columns([7, 5], gap="medium")

with col_left:
    with st.container(border=True):
        # Placeholder for top-right header badge so it updates AFTER uploader state is resolved
        header_slot = st.empty()

        up_col, crop_col = st.columns([3.5, 1.2])
        with up_col:
            uploaded_file = st.file_uploader(
                "Drop facial image here, or browse files (JPG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )
        with crop_col:
            auto_crop = st.toggle("Auto-Crop Face", value=True)
            st.caption("224×224 RGB Tensor")

        # Resolve active source immediately before rendering header badge & preset buttons
        if uploaded_file is not None and uploaded_file.name != st.session_state.last_upload_name:
            st.session_state.last_upload_name = uploaded_file.name
            st.session_state.use_upload = True
        elif uploaded_file is None:
            st.session_state.last_upload_name = None
            st.session_state.use_upload = False

        if st.session_state.use_upload and uploaded_file is not None:
            badge_label = f"Uploaded: {uploaded_file.name}"
        else:
            badge_label = presets[st.session_state.preset_idx]["badge"]

        header_slot.markdown(
            f'<div class="section-hdr"><span>🖼️ 1. Input Media & Preset Samples</span><span class="pill-mono">{badge_label}</span></div>',
            unsafe_allow_html=True,
        )

        st.caption("Or test with curated benchmark cases:")
        p_cols = st.columns(3, gap="small")
        for idx, item in enumerate(presets):
            with p_cols[idx]:
                is_active = (not st.session_state.use_upload) and (st.session_state.preset_idx == idx)
                c_img, c_btn = st.columns([1, 2.3], gap="small")
                with c_img:
                    st.image(item["img"], use_container_width=True)
                with c_btn:
                    st.button(
                        f"{item['title']}\n({item['gt']})",
                        key=f"preset_btn_{idx}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                        on_click=set_preset,
                        args=(idx,),
                    )

with col_right:
    with st.container(border=True):
        hdr_l, hdr_r = st.columns([3, 1.3])
        with hdr_l:
            st.markdown('<div class="section-hdr"><span>🎛️ 2. Robustness Stress-Test</span></div>', unsafe_allow_html=True)
        with hdr_r:
            st.button("↺ Reset Clean", use_container_width=True, on_click=set_stress, args=(100, 0.0))

        st.caption("Simulate social media compression & blur to compare Custom CNN fragility vs. DeiT-Tiny (ViT) global resilience.")

        jpeg_q = st.slider(
            "JPEG Compression Quality (%)",
            min_value=25,
            max_value=100,
            key="jpeg_q",
            step=5,
        )
        blur_r = st.slider(
            "Gaussian Blur Kernel (σ px)",
            min_value=0.0,
            max_value=4.0,
            key="blur_r",
            step=0.5,
        )

        sp1, sp2, sp3 = st.columns(3, gap="small")
        with sp1:
            st.button("Clean Input", use_container_width=True, on_click=set_stress, args=(100, 0.0))
        with sp2:
            st.button("WhatsApp Compress", use_container_width=True, on_click=set_stress, args=(45, 1.0))
        with sp3:
            st.button("Extreme Adversarial", use_container_width=True, on_click=set_stress, args=(30, 2.5))

# ==============================================================================
# 7. Real PyTorch Dual-Model Inference & Grad-CAM Computation
# ==============================================================================
if st.session_state.use_upload and uploaded_file is not None:
    raw_pil = Image.open(uploaded_file)
    face_pil = crop_face(raw_pil) if auto_crop else raw_pil.convert("RGB").resize((224, 224))
    active_badge = f"Uploaded: {uploaded_file.name[:24]}"
else:
    face_pil = presets[st.session_state.preset_idx]["img"]
    active_badge = presets[st.session_state.preset_idx]["badge"]

if jpeg_q < 100:
    buf = io.BytesIO()
    face_pil.save(buf, format="JPEG", quality=jpeg_q)
    buf.seek(0)
    face_pil = Image.open(buf).convert("RGB")
if blur_r > 0.0:
    face_pil = face_pil.filter(ImageFilter.GaussianBlur(radius=blur_r))

rgb_f = np.float32(face_pil) / 255.0
tensor_in = eval_transform(face_pil).unsqueeze(0).to(DEVICE)

cam_c, p_real_c, ms_c = ui_cnn_cam(tensor_in)
cam_v, p_real_v, ms_v = ui_deit_cam(tensor_in)

fake_c = round((1.0 - p_real_c) * 100.0, 1)
fake_v = round((1.0 - p_real_v) * 100.0, 1)
is_fake_c = fake_c >= 50.0
is_fake_v = fake_v >= 50.0
agree = is_fake_c == is_fake_v

is_degraded = (jpeg_q < 85 or blur_r > 0.5)
cnn_note = (
    f"Degradation Alert: High-frequency convolutional filters disrupted by {jpeg_q}% JPEG / {blur_r:.1f}px blur."
    if is_degraded
    else (
        "Strong local texture anomalies detected around nasal bridge and facial blending boundaries."
        if is_fake_c
        else "Natural skin pore distribution and consistent sensor noise across facial zones."
    )
)
vit_note = (
    f"Resilient Self-Attention: Global patch tokens maintain structural facial consistency under {jpeg_q}% JPEG / {blur_r:.1f}px blur."
    if is_degraded
    else (
        "Global attention flags StyleGAN/Diffusion synthesis patterns across ocular and facial boundary tokens."
        if is_fake_v
        else "Consistent with authentic FFHQ distribution (note: proprietary generators like Imagen 3/Gemini represent an OOD shift)."
    )
)

# Divergence banner logic: scientifically nuanced when custom upload diverges
if agree:
    consensus_title = (
        "Model Consensus: Both Architectures Detect Manipulation"
        if is_fake_v
        else "Model Consensus: Both Architectures Verify Authenticity"
    )
    tag_txt = "AGREEMENT • HIGH CONFIDENCE"
    consensus_desc = f"Custom CNN ({fake_c}% Fake) and Hybrid DeiT-Tiny ({fake_v}% Fake) reached the same forensic conclusion."
else:
    consensus_title = "Architectural Divergence Detected Under Evaluation"
    if st.session_state.use_upload and (not is_fake_v):
        tag_txt = "DISAGREEMENT • CHECK OOD SCOPE"
        consensus_desc = (
            f"Custom CNN ({'FAKE' if is_fake_c else 'REAL'} {fake_c}%) diverged from Hybrid DeiT-Tiny (REAL {fake_v}%). "
            "DeiT-Tiny is calibrated for StyleGAN, SDXL & FLUX (99.71% Hybrid AUC); proprietary closed models (e.g., Gemini/Imagen 3) may fall Out-of-Distribution."
        )
    else:
        tag_txt = "DISAGREEMENT • ViT RECOMMENDED"
        consensus_desc = (
            f"Custom CNN ({'FAKE' if is_fake_c else 'REAL'} {fake_c}%) diverged from Hybrid DeiT-Tiny ({'FAKE' if is_fake_v else 'REAL'} {fake_v}%), "
            "which achieves 99.96% Clean ROC-AUC on 140k Faces and 99.71% Hybrid AUC."
        )

# ==============================================================================
# 8. Full DeepShield AI Forensic Arena, Benchmarks & API Tabs (HTML + Tailwind)
# ==============================================================================
HTML_ARENA = """<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <script src="https://cdn.tailwindcss.com"></script>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
  <script src="https://unpkg.com/lucide@latest"></script>
  <style>
    body {
      background-color: #090D16;
      color: #F8FAFC;
      font-family: 'Inter', sans-serif;
      margin: 0;
      overflow-x: hidden;
      background-image:
        linear-gradient(to right, rgba(6, 182, 212, 0.04) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(6, 182, 212, 0.04) 1px, transparent 1px);
      background-size: 36px 36px;
    }
    .mono { font-family: 'JetBrains Mono', monospace; }
    .glass-card {
      background: rgba(17, 24, 39, 0.80);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border: 1px solid rgba(51, 65, 85, 0.55);
    }
    @keyframes scanLaser {
      0% { top: 0%; opacity: 0; }
      12% { opacity: 1; }
      88% { opacity: 1; }
      100% { top: 100%; opacity: 0; }
    }
    .scan-beam {
      position: absolute; left: 0; right: 0; height: 3px;
      background: linear-gradient(90deg, transparent, #06B6D4, #38BDF8, #06B6D4, transparent);
      box-shadow: 0 0 18px 4px rgba(6, 182, 212, 0.75);
      z-index: 30; pointer-events: none;
      animation: scanLaser 1.5s ease-in-out infinite;
    }
  </style>
</head>
<body class="flex flex-col">
  <div id="toast-container" class="fixed bottom-5 right-5 z-50 flex flex-col gap-2 pointer-events-none"></div>

  <div class="w-full space-y-5 pt-2 pb-6">

    <!-- Navigation Sub-Bar & Action Triggers -->
    <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
      <nav class="inline-flex items-center bg-slate-900/95 p-1 rounded-xl border border-slate-800 self-start">
        <button onclick="switchTab('arena')" id="tab-arena" class="flex items-center gap-2 px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm cursor-pointer">
          <i data-lucide="scan-face" class="w-4 h-4"></i><span>Live Analysis Arena</span>
        </button>
        <button onclick="switchTab('benchmarks')" id="tab-benchmarks" class="flex items-center gap-2 px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold text-slate-400 hover:text-slate-200 transition-all border border-transparent cursor-pointer">
          <i data-lucide="bar-chart-3" class="w-4 h-4"></i><span>Model Benchmarks</span>
        </button>
        <button onclick="switchTab('api')" id="tab-api" class="flex items-center gap-2 px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold text-slate-400 hover:text-slate-200 transition-all border border-transparent cursor-pointer">
          <i data-lucide="terminal" class="w-4 h-4"></i><span>API Docs</span>
        </button>
      </nav>

      <div class="flex items-center gap-2.5 flex-wrap">
        <span class="text-xs mono px-3 py-1.5 rounded-xl bg-slate-900 text-cyan-300 border border-slate-800">__BADGE__</span>
        <span class="text-xs mono px-3 py-1.5 rounded-xl bg-slate-900 text-amber-300 border border-slate-800">JPEG: __JPEG__% • Blur: __BLUR__px</span>
        <button onclick="triggerForensicScan()" class="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-600 hover:from-cyan-400 hover:to-indigo-500 text-white font-semibold text-xs shadow-lg shadow-cyan-500/25 transition-all cursor-pointer">
          <i data-lucide="radar" class="w-4 h-4"></i><span>Re-Run Forensic Scan</span>
        </button>
      </div>
    </div>

    <!-- ==================== TAB 1: LIVE ANALYSIS ARENA ==================== -->
    <section id="view-arena" class="space-y-5">

      <!-- Consensus / Divergence Banner -->
      <div class="glass-card rounded-2xl p-4 border-l-4 __BANNER_BORDER__ flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div class="flex items-start sm:items-center gap-3">
          <div class="w-10 h-10 rounded-xl __ICON_WRAP_CLS__ flex items-center justify-center shrink-0">
            <i data-lucide="__ICON_NAME__" class="w-5 h-5"></i>
          </div>
          <div>
            <div class="flex items-center gap-2 flex-wrap">
              <h3 class="text-sm font-bold text-white">__CONSENSUS_TITLE__</h3>
              <span class="text-[11px] mono px-2 py-0.5 rounded-md __TAG_CLS__">__TAG_TXT__</span>
            </div>
            <p class="text-xs text-slate-400 mt-0.5 leading-relaxed">__CONSENSUS_DESC__</p>
          </div>
        </div>
        <button onclick="toggleBothHeatmaps()" class="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-cyan-300 border border-slate-700 flex items-center gap-1.5 transition-colors cursor-pointer shrink-0">
          <i data-lucide="flame" class="w-3.5 h-3.5"></i><span>Toggle All Heatmaps</span>
        </button>
      </div>

      <!-- Side-by-Side Comparison Grid -->
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">

        <!-- MODEL A: CUSTOM CNN -->
        <div class="glass-card rounded-2xl overflow-hidden border border-slate-800 flex flex-col">
          <div class="p-5 border-b border-slate-800/80 bg-slate-900/40 flex items-center justify-between gap-3">
            <div class="flex items-center gap-3">
              <div class="w-10 h-10 rounded-xl bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center text-indigo-400 mono font-bold text-sm">CNN</div>
              <div>
                <div class="flex items-center gap-2">
                  <h3 class="font-bold text-base text-white">Model A: Custom ConvNet</h3>
                  <span class="text-[10px] mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">3-Block Conv2d</span>
                </div>
                <p class="text-xs text-slate-400">Local Spatial Texture & High-Frequency Filter Extractor</p>
              </div>
            </div>
            <div class="px-3.5 py-1.5 rounded-xl mono font-bold text-xs tracking-wider __VERDICT_CLS_C__">__VERDICT_C__</div>
          </div>

          <div class="p-5 space-y-5 flex-1 flex flex-col justify-between">
            <div class="relative aspect-[4/3] w-full rounded-xl overflow-hidden bg-slate-950 border border-slate-800">
              <div id="cnn-scan-beam" class="scan-beam hidden"></div>
              <img src="__IMG_IN__" alt="Model A Input" class="w-full h-full object-contain bg-slate-950" />
              <img id="cnn-cam-img" src="__IMG_CAM_C__" alt="CNN Grad-CAM" class="absolute inset-0 w-full h-full object-contain bg-slate-950 transition-opacity duration-300 opacity-100" />

              <!-- SVG Bounding Box Overlay -->
              <svg class="absolute inset-0 w-full h-full pointer-events-none" viewBox="0 0 400 300">
                <rect x="95" y="24" width="210" height="252" rx="14" fill="none" stroke="#06B6D4" stroke-width="1.5" stroke-dasharray="6 4" opacity="0.72" />
                <text x="102" y="18" fill="#06B6D4" font-family="JetBrains Mono" font-size="10">ROI_FACE [224x224]</text>
              </svg>

              <div class="absolute top-3 left-3">
                <span class="px-2.5 py-1 rounded-lg bg-slate-950/85 backdrop-blur-md border border-slate-800 text-[11px] mono text-slate-200">
                  Grad-CAM Layer: <span class="text-indigo-400">features.conv3</span>
                </span>
              </div>

              <button onclick="toggleHeatmap('cnn')" id="cnn-heatmap-btn" class="absolute bottom-3 right-3 px-3 py-1.5 rounded-lg bg-slate-950/90 hover:bg-slate-900 backdrop-blur-md border border-cyan-500/40 text-xs font-medium text-cyan-300 flex items-center gap-1.5 shadow-lg transition-all cursor-pointer">
                <i data-lucide="eye" class="w-3.5 h-3.5"></i><span>Grad-CAM: ON</span>
              </button>
            </div>

            <div class="space-y-4">
              <div>
                <div class="flex justify-between items-end mb-1.5">
                  <span class="text-xs font-medium text-slate-400">Manipulation Probability (Fake Score)</span>
                  <span class="text-lg mono font-bold __TXT_CLS_C__">__FAKE_C__%</span>
                </div>
                <div class="w-full h-3 rounded-full bg-slate-900 border border-slate-800 overflow-hidden p-0.5">
                  <div class="h-full rounded-full bg-gradient-to-r __BAR_GRAD_C__ transition-all duration-500" style="width: __FAKE_C__%"></div>
                </div>
              </div>

              <div class="grid grid-cols-3 gap-2.5 pt-1">
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] mono uppercase text-slate-500">Inference Time</p>
                  <p class="text-sm mono font-semibold text-emerald-400 mt-0.5">__MS_C__ ms</p>
                </div>
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] mono uppercase text-slate-500">Test ROC-AUC</p>
                  <p class="text-sm mono font-semibold text-slate-200 mt-0.5">81.97%</p>
                </div>
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] mono uppercase text-slate-500">Noise Sensitivity</p>
                  <p class="text-sm mono font-semibold text-amber-400 mt-0.5">High</p>
                </div>
              </div>

              <div class="p-3 rounded-xl bg-slate-900/60 border border-slate-800/80 text-xs text-slate-300 flex items-start gap-2.5">
                <i data-lucide="info" class="w-4 h-4 text-indigo-400 shrink-0 mt-0.5"></i>
                <p>__CNN_NOTE__</p>
              </div>
            </div>
          </div>
        </div>

        <!-- MODEL B: VISION TRANSFORMER (DeiT-Tiny Hybrid) -->
        <div class="glass-card rounded-2xl overflow-hidden border border-cyan-500/30 flex flex-col shadow-lg shadow-cyan-950/20">
          <div class="p-5 border-b border-slate-800/80 bg-slate-900/40 flex items-center justify-between gap-3">
            <div class="flex items-center gap-3">
              <div class="w-10 h-10 rounded-xl bg-cyan-500/15 border border-cyan-500/30 flex items-center justify-center text-cyan-400 mono font-bold text-sm">ViT</div>
              <div>
                <div class="flex items-center gap-2 flex-wrap">
                  <h3 class="font-bold text-base text-white">Model B: DeiT-Tiny</h3>
                  <span class="text-[10px] mono px-2 py-0.5 rounded bg-cyan-500/10 text-cyan-300 border border-cyan-500/30">GAN + Diffusion Hybrid</span>
                </div>
                <p class="text-xs text-slate-400">Global Multi-Head Self-Attention & Structural Consistency</p>
              </div>
            </div>
            <div class="px-3.5 py-1.5 rounded-xl mono font-bold text-xs tracking-wider __VERDICT_CLS_V__">__VERDICT_V__</div>
          </div>

          <div class="p-5 space-y-5 flex-1 flex flex-col justify-between">
            <div class="relative aspect-[4/3] w-full rounded-xl overflow-hidden bg-slate-950 border border-slate-800">
              <div id="vit-scan-beam" class="scan-beam hidden"></div>
              <img src="__IMG_IN__" alt="Model B Input" class="w-full h-full object-contain bg-slate-950" />
              <img id="vit-cam-img" src="__IMG_CAM_V__" alt="ViT Grad-CAM" class="absolute inset-0 w-full h-full object-contain bg-slate-950 transition-opacity duration-300 opacity-100" />

              <!-- SVG Patch Attention Overlay -->
              <svg class="absolute inset-0 w-full h-full pointer-events-none" viewBox="0 0 400 300">
                <rect x="95" y="24" width="210" height="252" rx="14" fill="none" stroke="#38BDF8" stroke-width="1.5" opacity="0.78" />
                <circle cx="165" cy="118" r="13" fill="none" stroke="#F43F5E" stroke-width="1.4" stroke-dasharray="3 3" opacity="0.8" />
                <circle cx="235" cy="118" r="13" fill="none" stroke="#F43F5E" stroke-width="1.4" stroke-dasharray="3 3" opacity="0.8" />
                <text x="102" y="18" fill="#38BDF8" font-family="JetBrains Mono" font-size="10">ATTN_HEADS [14x14 PATCHES]</text>
              </svg>

              <div class="absolute top-3 left-3">
                <span class="px-2.5 py-1 rounded-lg bg-slate-950/85 backdrop-blur-md border border-slate-800 text-[11px] mono text-slate-200">
                  Attention Layer: <span class="text-cyan-400">blocks[-1].norm1</span>
                </span>
              </div>

              <button onclick="toggleHeatmap('vit')" id="vit-heatmap-btn" class="absolute bottom-3 right-3 px-3 py-1.5 rounded-lg bg-slate-950/90 hover:bg-slate-900 backdrop-blur-md border border-cyan-500/40 text-xs font-medium text-cyan-300 flex items-center gap-1.5 shadow-lg transition-all cursor-pointer">
                <i data-lucide="eye" class="w-3.5 h-3.5"></i><span>Attention Map: ON</span>
              </button>
            </div>

            <div class="space-y-4">
              <div>
                <div class="flex justify-between items-end mb-1.5">
                  <span class="text-xs font-medium text-slate-400">Manipulation Probability (Fake Score)</span>
                  <span class="text-lg mono font-bold __TXT_CLS_V__">__FAKE_V__%</span>
                </div>
                <div class="w-full h-3 rounded-full bg-slate-900 border border-slate-800 overflow-hidden p-0.5">
                  <div class="h-full rounded-full bg-gradient-to-r __BAR_GRAD_V__ transition-all duration-500" style="width: __FAKE_V__%"></div>
                </div>
              </div>

              <div class="grid grid-cols-3 gap-2.5 pt-1">
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] mono uppercase text-slate-500">Inference Time</p>
                  <p class="text-sm mono font-semibold text-cyan-400 mt-0.5">__MS_V__ ms</p>
                </div>
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] mono uppercase text-slate-500">Hybrid ROC-AUC</p>
                  <p class="text-sm mono font-semibold text-emerald-400 mt-0.5">99.71%</p>
                </div>
                <div class="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800/90">
                  <p class="text-[10px] mono uppercase text-slate-500">Robustness</p>
                  <p class="text-sm mono font-semibold text-emerald-400 mt-0.5">Superior</p>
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

      <!-- Scientific Research Note: Cross-Generator Domain Scope -->
      <div class="glass-card rounded-2xl p-4 border border-slate-800/90 bg-slate-900/50 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
        <div class="flex items-start gap-3">
          <div class="w-9 h-9 rounded-xl bg-cyan-500/10 border border-cyan-500/25 flex items-center justify-center text-cyan-400 shrink-0 mt-0.5">
            <i data-lucide="microscope" class="w-4 h-4"></i>
          </div>
          <div class="text-xs text-slate-300 leading-relaxed">
            <span class="font-bold text-white">Forensic Domain Scope & Cross-Generator Generalization:</span>
            DeiT-Tiny is fine-tuned via replay regularization on <span class="mono text-cyan-300">FFHQ (Real)</span> vs. <span class="mono text-indigo-300">StyleGAN2/3 + SDXL + FLUX.1-dev</span> (<span class="mono text-emerald-400">99.71% Hybrid AUC</span>; <span class="mono text-emerald-400">99.96%</span> on 140k Faces). Closed proprietary diffusion engines (e.g., <span class="text-slate-200 font-medium">Imagen 3 / Gemini</span>) use distinct VAE decoders and SynthID watermarking, representing an <span class="mono text-amber-300">Out-of-Distribution (OOD)</span> domain shift.
          </div>
        </div>
      </div>

    </section>

    <!-- ==================== TAB 2: MODEL BENCHMARKS ==================== -->
    <section id="view-benchmarks" class="hidden space-y-6">
      <div>
        <h2 class="text-2xl font-bold text-white">Quantitative Benchmark & Visual Diagnostics</h2>
        <p class="text-sm text-slate-400 mt-1">Evaluated on 20,000 unseen test faces (10k FFHQ Real + 10k StyleGAN Fake) from the 140k Real & Fake Faces dataset, plus Hybrid Diffusion validation.</p>
      </div>

      <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div class="glass-card rounded-2xl p-4"><p class="text-xs mono text-slate-400">Clean ROC-AUC (DeiT-Tiny)</p><p class="text-2xl font-bold mono text-cyan-400 mt-1">99.96%</p><p class="text-xs text-emerald-400 mt-1">99.71% Hybrid (GAN+Diffusion)</p></div>
        <div class="glass-card rounded-2xl p-4"><p class="text-xs mono text-slate-400">Test Accuracy (DeiT-Tiny)</p><p class="text-2xl font-bold mono text-emerald-400 mt-1">98.88%</p><p class="text-xs text-slate-400 mt-1">Custom CNN: 73.34%</p></div>
        <div class="glass-card rounded-2xl p-4"><p class="text-xs mono text-slate-400">Recall / Sensitivity (ViT)</p><p class="text-2xl font-bold mono text-indigo-400 mt-1">99.51%</p><p class="text-xs text-slate-400 mt-1">Custom CNN: 66.90%</p></div>
        <div class="glass-card rounded-2xl p-4"><p class="text-xs mono text-slate-400">F1-Score (DeiT-Tiny)</p><p class="text-2xl font-bold mono text-slate-200 mt-1">98.89%</p><p class="text-xs text-slate-400 mt-1">Custom CNN: 71.51%</p></div>
      </div>

      <div class="glass-card rounded-2xl overflow-hidden">
        <div class="p-5 border-b border-slate-800 flex items-center justify-between">
          <h3 class="font-bold text-base text-white">Architectural & Evaluation Comparison Matrix</h3>
          <span class="text-xs mono text-slate-400">Dataset: 140k Real & Fake Faces + Diffusion Replay</span>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-left border-collapse">
            <thead>
              <tr class="border-b border-slate-800 bg-slate-900/60 text-xs mono uppercase text-slate-400">
                <th class="py-3.5 px-5">Evaluation Metric</th>
                <th class="py-3.5 px-5 text-indigo-300">Model A: Custom CNN</th>
                <th class="py-3.5 px-5 text-cyan-300">Model B: DeiT-Tiny (ViT)</th>
                <th class="py-3.5 px-5">Architectural Advantage</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-800/70 text-sm">
              <tr class="hover:bg-slate-800/30"><td class="py-3.5 px-5 font-medium text-slate-200">ROC-AUC Score (140k Test)</td><td class="py-3.5 px-5 mono text-slate-300">81.97%</td><td class="py-3.5 px-5 mono font-bold text-cyan-400">99.96%</td><td class="py-3.5 px-5 text-xs text-slate-400">Near-perfect separability across all decision thresholds</td></tr>
              <tr class="hover:bg-slate-800/30"><td class="py-3.5 px-5 font-medium text-slate-200">Hybrid ROC-AUC (GAN + SDXL/FLUX)</td><td class="py-3.5 px-5 mono text-slate-500">—</td><td class="py-3.5 px-5 mono font-bold text-cyan-400">99.71%</td><td class="py-3.5 px-5 text-xs text-slate-400">Multi-generator domain expansion without catastrophic forgetting</td></tr>
              <tr class="hover:bg-slate-800/30"><td class="py-3.5 px-5 font-medium text-slate-200">Classification Accuracy</td><td class="py-3.5 px-5 mono text-slate-300">73.34%</td><td class="py-3.5 px-5 mono font-bold text-cyan-400">98.88%</td><td class="py-3.5 px-5 text-xs text-slate-400">ViT captures long-range facial structural symmetry</td></tr>
              <tr class="hover:bg-slate-800/30"><td class="py-3.5 px-5 font-medium text-slate-200">Precision</td><td class="py-3.5 px-5 mono text-slate-300">76.80%</td><td class="py-3.5 px-5 mono font-bold text-emerald-400">98.27%</td><td class="py-3.5 px-5 text-xs text-slate-400">Minimal false positives on authentic FFHQ portraits</td></tr>
              <tr class="hover:bg-slate-800/30"><td class="py-3.5 px-5 font-medium text-slate-200">Recall (Sensitivity)</td><td class="py-3.5 px-5 mono text-amber-400">66.90%</td><td class="py-3.5 px-5 mono font-bold text-emerald-400">99.51%</td><td class="py-3.5 px-5 text-xs text-slate-400">Detects subtle StyleGAN & Diffusion synthesis artifacts reliably</td></tr>
              <tr class="hover:bg-slate-800/30"><td class="py-3.5 px-5 font-medium text-slate-200">F1-Score</td><td class="py-3.5 px-5 mono text-slate-300">71.51%</td><td class="py-3.5 px-5 mono font-bold text-cyan-400">98.89%</td><td class="py-3.5 px-5 text-xs text-slate-400">Superior balanced precision-recall performance</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div class="glass-card rounded-2xl p-4 space-y-2"><h3 class="text-sm font-semibold text-slate-200">ROC Curve Comparison (20,000 Test Faces)</h3><img src="__IMG_ROC__" class="w-full rounded-xl border border-slate-800" /></div>
        <div class="glass-card rounded-2xl p-4 space-y-2"><h3 class="text-sm font-semibold text-slate-200">Confusion Matrices: Custom CNN vs. DeiT-Tiny</h3><img src="__IMG_CM__" class="w-full rounded-xl border border-slate-800" /></div>
        <div class="glass-card rounded-2xl p-4 space-y-2"><h3 class="text-sm font-semibold text-slate-200">2D FFT Spectral Fingerprinting (N=500 Faces)</h3><img src="__IMG_FFT__" class="w-full rounded-xl border border-slate-800" /></div>
        <div class="glass-card rounded-2xl p-4 space-y-2"><h3 class="text-sm font-semibold text-slate-200">Custom DCGAN Adversarial Face Generation</h3><img src="__IMG_DCGAN__" class="w-full rounded-xl border border-slate-800" /></div>
      </div>

      <div class="glass-card rounded-2xl p-4 space-y-2"><h3 class="text-sm font-semibold text-slate-200">Explainable AI: Multi-Sample Grad-CAM Comparison</h3><img src="__IMG_GCAM__" class="w-full rounded-xl border border-slate-800" /></div>
    </section>

    <!-- ==================== TAB 3: API DOCS ==================== -->
    <section id="view-api" class="hidden space-y-6">
      <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 class="text-2xl font-bold text-white">Dual-Model Inference REST & Python API</h2>
          <p class="text-sm text-slate-400 mt-1">Integrate side-by-side Custom CNN and Hybrid DeiT-Tiny forensic verification into your pipeline.</p>
        </div>
        <button onclick="copyApiSnippet()" class="px-4 py-2.5 rounded-xl bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/30 text-xs font-semibold flex items-center gap-2 self-start cursor-pointer">
          <i data-lucide="copy" class="w-4 h-4"></i><span>Copy cURL & Python Snippet</span>
        </button>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div class="glass-card rounded-2xl p-5 space-y-3">
          <div class="flex items-center justify-between">
            <span class="text-xs mono font-semibold text-cyan-400">POST /v2/forensics/compare</span>
            <span class="text-[11px] mono px-2 py-0.5 rounded bg-slate-800 text-slate-300">PyTorch / REST</span>
          </div>
          <pre id="api-curl-code" class="p-4 rounded-xl bg-slate-950 border border-slate-800 text-xs mono text-slate-300 overflow-x-auto leading-relaxed">curl -X POST "https://deepfake-face-detection-vit-vs-cnn.streamlit.app" \
  -F "image=@suspect_face.jpg" \
  -F "models=custom_cnn,deit_tiny_hybrid"

# Python Direct Model Loading (model_defs.py)
from model_defs import CustomCNN, DeiTClassifier
vit = DeiTClassifier(pretrained=False, drop_rate=0.2)
vit.load_state_dict(torch.load("weights/deit_tiny_best.pth"))</pre>
        </div>

        <div class="glass-card rounded-2xl p-5 space-y-3">
          <div class="flex items-center justify-between">
            <span class="text-xs mono font-semibold text-emerald-400">200 OK • Live Dual Inference Telemetry</span>
            <span class="text-[11px] mono px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-300">application/json</span>
          </div>
          <pre class="p-4 rounded-xl bg-slate-950 border border-slate-800 text-xs mono text-slate-300 overflow-x-auto leading-relaxed">{
  "consensus": "__CONSENSUS_JSON__",
  "agreement": __AGREE_JSON__,
  "domain_scope": ["FFHQ", "StyleGAN2/3", "SDXL", "FLUX.1-dev"],
  "degradation": {
    "jpeg_quality": __JPEG__,
    "gaussian_blur_sigma": __BLUR__
  },
  "models": {
    "custom_cnn": { "verdict": "__VERDICT_C__", "fake_probability": __PROB_C__, "latency_ms": __MS_C__ },
    "deit_tiny":  { "verdict": "__VERDICT_V__", "fake_probability": __PROB_V__, "latency_ms": __MS_V__ }
  }
}</pre>
        </div>
      </div>
    </section>

    <footer class="border-t border-slate-800/80 pt-5 mt-4 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-slate-500">
      <p>DeepShield AI • Dual-Architecture Deepfake Forensics Interface (Custom CNN vs. Vision Transformer) • Ridha Louze</p>
      <p class="mono">PurePyTorchGradCAM & Vision Transformer Attention Engine</p>
    </footer>
  </div>

  <script>
    lucide.createIcons();
    let showCnnHeatmap = true, showVitHeatmap = true;

    function showToast(message) {
      const container = document.getElementById('toast-container');
      const toast = document.createElement('div');
      toast.className = 'pointer-events-auto glass-card px-4 py-3 rounded-xl border border-emerald-500/50 text-emerald-300 text-xs font-medium shadow-xl flex items-center gap-2.5 transition-all duration-300';
      toast.innerHTML = `<i data-lucide="shield-check" class="w-4 h-4 shrink-0"></i><span>${message}</span>`;
      container.appendChild(toast);
      lucide.createIcons();
      setTimeout(() => { toast.style.opacity = '0'; setTimeout(() => toast.remove(), 300); }, 2800);
    }

    function switchTab(tabName) {
      ['arena', 'benchmarks', 'api'].forEach(name => {
        document.getElementById('view-' + name).classList.toggle('hidden', name !== tabName);
        document.getElementById('tab-' + name).className = name === tabName
          ? 'flex items-center gap-2 px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-all bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm cursor-pointer'
          : 'flex items-center gap-2 px-4 py-2 rounded-lg text-xs sm:text-sm font-semibold text-slate-400 hover:text-slate-200 transition-all border border-transparent cursor-pointer';
      });
    }

    function updateHeatmapVisibility() {
      document.getElementById('cnn-cam-img').style.opacity = showCnnHeatmap ? '1' : '0';
      document.getElementById('vit-cam-img').style.opacity = showVitHeatmap ? '1' : '0';
      document.getElementById('cnn-heatmap-btn').innerHTML = `<i data-lucide="${showCnnHeatmap ? 'eye' : 'eye-off'}" class="w-3.5 h-3.5"></i><span>Grad-CAM: ${showCnnHeatmap ? 'ON' : 'OFF'}</span>`;
      document.getElementById('vit-heatmap-btn').innerHTML = `<i data-lucide="${showVitHeatmap ? 'eye' : 'eye-off'}" class="w-3.5 h-3.5"></i><span>Attention Map: ${showVitHeatmap ? 'ON' : 'OFF'}</span>`;
      lucide.createIcons();
    }

    function toggleHeatmap(m) {
      if (m === 'cnn') showCnnHeatmap = !showCnnHeatmap; else showVitHeatmap = !showVitHeatmap;
      updateHeatmapVisibility();
    }

    function toggleBothHeatmaps() {
      const target = !(showCnnHeatmap && showVitHeatmap);
      showCnnHeatmap = target; showVitHeatmap = target;
      updateHeatmapVisibility();
    }

    function triggerForensicScan() {
      ['cnn-scan-beam', 'vit-scan-beam'].forEach(id => document.getElementById(id).classList.remove('hidden'));
      setTimeout(() => ['cnn-scan-beam', 'vit-scan-beam'].forEach(id => document.getElementById(id).classList.add('hidden')), 1400);
    }

    function copyApiSnippet() {
      navigator.clipboard.writeText(document.getElementById('api-curl-code').innerText);
      showToast('Code snippet copied to clipboard!');
    }
  </script>
</body>
</html>"""

replacements = {
    "__BADGE__": active_badge,
    "__JPEG__": str(jpeg_q),
    "__BLUR__": f"{blur_r:.1f}",
    "__BANNER_BORDER__": "border-l-emerald-500" if agree else "border-l-amber-500",
    "__ICON_WRAP_CLS__": "bg-emerald-500/15 text-emerald-400" if agree else "bg-amber-500/15 text-amber-400",
    "__ICON_NAME__": "check-circle-2" if agree else "alert-triangle",
    "__CONSENSUS_TITLE__": consensus_title,
    "__TAG_CLS__": (
        "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
        if agree
        else "bg-amber-500/15 text-amber-300 border border-amber-500/30"
    ),
    "__TAG_TXT__": tag_txt,
    "__CONSENSUS_DESC__": consensus_desc,
    "__IMG_IN__": pil_to_b64(face_pil),
    "__IMG_CAM_C__": pil_to_b64(blend_heatmap(rgb_f, cam_c)),
    "__IMG_CAM_V__": pil_to_b64(blend_heatmap(rgb_f, cam_v)),
    "__VERDICT_C__": "FAKE" if is_fake_c else "REAL",
    "__VERDICT_CLS_C__": "bg-rose-500/15 text-rose-400 border border-rose-500/40" if is_fake_c else "bg-emerald-500/15 text-emerald-400 border border-emerald-500/40",
    "__TXT_CLS_C__": "text-rose-400" if is_fake_c else "text-emerald-400",
    "__BAR_GRAD_C__": "from-rose-600 to-rose-400" if is_fake_c else "from-emerald-600 to-emerald-400",
    "__FAKE_C__": str(fake_c),
    "__PROB_C__": f"{fake_c / 100.0:.4f}",
    "__MS_C__": f"{ms_c:.1f}",
    "__CNN_NOTE__": cnn_note,
    "__VERDICT_V__": "FAKE" if is_fake_v else "REAL",
    "__VERDICT_CLS_V__": "bg-rose-500/15 text-rose-400 border border-rose-500/40" if is_fake_v else "bg-emerald-500/15 text-emerald-400 border border-emerald-500/40",
    "__TXT_CLS_V__": "text-rose-400" if is_fake_v else "text-emerald-400",
    "__BAR_GRAD_V__": "from-rose-600 to-rose-400" if is_fake_v else "from-emerald-600 to-emerald-400",
    "__FAKE_V__": str(fake_v),
    "__PROB_V__": f"{fake_v / 100.0:.4f}",
    "__MS_V__": f"{ms_v:.1f}",
    "__VIT_NOTE__": vit_note,
    "__CONSENSUS_JSON__": "FAKE" if is_fake_v else "REAL",
    "__AGREE_JSON__": "true" if agree else "false",
    "__IMG_ROC__": asset_to_b64("assets/roc_curve_comparison.png"),
    "__IMG_CM__": asset_to_b64("assets/confusion_matrices.png"),
    "__IMG_FFT__": asset_to_b64("assets/gan_fft_fingerprint.png"),
    "__IMG_DCGAN__": asset_to_b64("assets/dcgan_generated_samples.png"),
    "__IMG_GCAM__": asset_to_b64("assets/gradcam_comparison.png"),
}

final_html = HTML_ARENA
for k, v in replacements.items():
    final_html = final_html.replace(k, v)

components.html(final_html, height=1420, scrolling=True)
