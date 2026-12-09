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

st.set_page_config(page_title="DeepShield AI | Deepfake Forensics", page_icon="🛡️", layout="wide", initial_sidebar_state="collapsed")
st.markdown("<style>#MainMenu,header,footer{visibility:hidden}.stApp{background-color:#090D16;color:#F8FAFC}.block-container{padding:.6rem 1rem 0!important;max-width:100%!important}</style>", unsafe_allow_html=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class PurePyTorchGradCAM:
    def __init__(self, model, target_layer, is_vit=False):
        self.model, self.is_vit = model, is_vit
        self.activations = self.gradients = None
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
        ms = (time.perf_counter() - t0) * 1000.0
        (-logits.sum() if prob_real < 0.5 else logits.sum()).backward()
        acts = self._to_spatial(self.activations) if self.is_vit else self.activations
        grads = self._to_spatial(self.gradients) if self.is_vit else self.gradients
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.interpolate(torch.relu((weights * acts).sum(dim=1, keepdim=True)), size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, prob_real, ms


def blend_heatmap(rgb_float, cam_mask, alpha=0.48):
    heatmap = plt.get_cmap("jet")(cam_mask)[..., :3].astype(np.float32)
    return Image.fromarray((np.clip(rgb_float * (1.0 - alpha) + heatmap * alpha, 0.0, 1.0) * 255).astype(np.uint8))


def pil_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


@st.cache_data
def asset_to_b64(path, max_w=820):
    if not os.path.exists(path):
        return ""
    img = Image.open(path).convert("RGB")
    if img.width > max_w:
        img = img.resize((max_w, int(img.height * max_w / img.width)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


@st.cache_resource
def load_models():
    cnn = CustomCNN(dropout_rate=0.3).to(DEVICE)
    cnn.load_state_dict(torch.load("weights/custom_cnn_best.pth", map_location=DEVICE))
    cnn.eval()
    deit = DeiTClassifier(pretrained=False, drop_rate=0.2).to(DEVICE)
    deit.load_state_dict(torch.load("weights/deit_tiny_best.pth", map_location=DEVICE))
    deit.eval()
    last_conv = [m for m in cnn.modules() if isinstance(m, nn.Conv2d)][-1]
    return cnn, deit, PurePyTorchGradCAM(cnn, last_conv, False), PurePyTorchGradCAM(deit, deit.model.blocks[-1].norm1, True)


@st.cache_resource
def load_face_detector():
    try:
        import cv2
        if hasattr(cv2, "CascadeClassifier"):
            xml = getattr(getattr(cv2, "data", None), "haarcascades", "") + "haarcascade_frontalface_default.xml"
            if not os.path.exists(xml):
                xml = "/tmp/haarcascade_frontalface_default.xml"
                if not os.path.exists(xml):
                    urllib.request.urlretrieve("https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml", xml)
            c = cv2.CascadeClassifier(xml)
            if not c.empty():
                return cv2, c
    except Exception:
        pass
    return None, None


cnn_model, deit_model, ui_cnn_cam, ui_deit_cam = load_models()
cv2_mod, face_cascade = load_face_detector()


@st.cache_resource
def get_presets():
    samples = {}
    if os.path.exists("assets/dataset_samples.png"):
        g = Image.open("assets/dataset_samples.png").convert("RGB")
        w, h = g.size
        boxes = {
            "Sample #1: Authentic FFHQ (Real)": (int(w * 0.05), int(h * 0.54), int(w * 0.26), int(h * 0.94)),
            "Sample #2: StyleGAN Swap (Fake)": (int(w * 0.05), int(h * 0.12), int(w * 0.26), int(h * 0.50)),
            "Sample #3: StyleGAN Hard Case (Fake)": (int(w * 0.52), int(h * 0.12), int(w * 0.73), int(h * 0.50)),
        }
        for k, b in boxes.items():
            samples[k] = g.crop(b).resize((224, 224))
    else:
        for k in ["Sample #1: Authentic FFHQ (Real)", "Sample #2: StyleGAN Swap (Fake)", "Sample #3: StyleGAN Hard Case (Fake)"]:
            samples[k] = Image.new("RGB", (224, 224), (24, 34, 52))
    return samples


presets = get_presets()


def crop_face(pil_img, margin=0.25):
    rgb = pil_img.convert("RGB")
    arr = np.array(rgb)
    if cv2_mod and face_cascade:
        gray = cv2_mod.cvtColor(arr, cv2_mod.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            pw, ph = int(w * margin), int(h * margin)
            return Image.fromarray(arr[max(0, y - ph):min(arr.shape[0], y + h + ph), max(0, x - pw):min(arr.shape[1], x + w + pw)]).resize((224, 224))
    w, h = rgb.size
    s = min(w, h)
    return rgb.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((224, 224))


with st.container():
    c1, c2, c3, c4, c5 = st.columns([2.2, 2.2, 1.6, 1.6, 1.1])
    with c1:
        selected_preset = st.selectbox("Curated Dataset Case", list(presets.keys()), index=1)
    with c2:
        uploaded_file = st.file_uploader("Or Upload Custom Face Image", type=["jpg", "jpeg", "png", "webp"])
    with c3:
        jpeg_q = st.slider("JPEG Quality (%)", 25, 100, 100, 5)
    with c4:
        blur_r = st.slider("Gaussian Blur (σ)", 0.0, 4.0, 0.0, 0.5)
    with c5:
        auto_crop = st.toggle("Auto-Crop Face", True)

if uploaded_file is not None:
    raw = Image.open(uploaded_file)
    face = crop_face(raw) if auto_crop else raw.convert("RGB").resize((224, 224))
    badge = f"Uploaded: {uploaded_file.name[:22]}"
else:
    face = presets[selected_preset]
    badge = selected_preset

if jpeg_q < 100:
    b = io.BytesIO()
    face.save(b, format="JPEG", quality=jpeg_q)
    b.seek(0)
    face = Image.open(b).convert("RGB")
if blur_r > 0:
    face = face.filter(ImageFilter.GaussianBlur(radius=blur_r))

rgb_f = np.float32(face) / 255.0
tin = eval_transform(face).unsqueeze(0).to(DEVICE)
cam_c, p_real_c, ms_c = ui_cnn_cam(tin)
cam_v, p_real_v, ms_v = ui_deit_cam(tin)

fake_c = round((1.0 - p_real_c) * 100.0, 1)
fake_v = round((1.0 - p_real_v) * 100.0, 1)
is_fake_c, is_fake_v = fake_c >= 50.0, fake_v >= 50.0
agree = is_fake_c == is_fake_v

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <script src="https://cdn.tailwindcss.com"></script>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
  <script src="https://unpkg.com/lucide@latest"></script>
  <style>
    body { background:#090D16; color:#F8FAFC; font-family:'Inter',sans-serif; overflow-x:hidden;
           background-image:linear-gradient(to right,rgba(6,182,212,.04) 1px,transparent 1px),linear-gradient(to bottom,rgba(6,182,212,.04) 1px,transparent 1px); background-size:36px 36px; }
    .mono { font-family:'JetBrains Mono',monospace; }
    .glass { background:rgba(17,24,39,.82); backdrop-filter:blur(14px); border:1px solid rgba(51,65,85,.55); }
    @keyframes scan { 0%{top:0;opacity:0} 15%{opacity:1} 85%{opacity:1} 100%{top:100%;opacity:0} }
    .beam { position:absolute; left:0; right:0; height:3px; background:linear-gradient(90deg,transparent,#06B6D4,#38BDF8,transparent); box-shadow:0 0 18px 4px rgba(6,182,212,.75); z-index:30; animation:scan 1.4s ease-in-out infinite; }
  </style>
</head>
<body class="min-h-screen flex flex-col">
  <header class="glass rounded-2xl mx-2 mt-1 px-5 h-16 flex items-center justify-between">
    <div class="flex items-center gap-3">
      <div class="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-indigo-600 flex items-center justify-center"><i data-lucide="shield-check" class="w-5 h-5 text-white"></i></div>
      <div>
        <span class="font-bold text-lg text-white">DeepShield<span class="text-cyan-400">AI</span></span>
        <span class="ml-2 px-2 py-0.5 rounded-full text-[10px] mono font-semibold bg-cyan-500/10 text-cyan-400 border border-cyan-500/30">v2.4 FORENSIC</span>
        <p class="text-[11px] text-slate-400">Dual-Architecture Deepfake Detection Studio • Ridha Louze</p>
      </div>
    </div>
    <nav class="flex bg-slate-900/90 p-1 rounded-xl border border-slate-800 gap-1">
      <button onclick="tab('arena')" id="b-arena" class="px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 cursor-pointer">Live Analysis</button>
      <button onclick="tab('bench')" id="b-bench" class="px-3.5 py-1.5 rounded-lg text-xs font-semibold text-slate-400 hover:text-white cursor-pointer">Model Benchmarks</button>
      <button onclick="tab('api')" id="b-api" class="px-3.5 py-1.5 rounded-lg text-xs font-semibold text-slate-400 hover:text-white cursor-pointer">API & Specs</button>
    </nav>
    <div class="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-900 border border-slate-800 text-xs mono text-slate-300">
      <span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span><span>PyTorch Online</span>
    </div>
  </header>

  <main class="max-w-7xl w-full mx-auto px-4 py-6 space-y-6">
    <section id="v-arena" class="space-y-5">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 class="text-2xl font-bold text-white">Side-by-Side Deepfake Forensic Arena</h1>
          <p class="text-xs text-slate-400 mt-0.5">Custom CNN (Local Convolutions) vs. DeiT-Tiny Vision Transformer (Global Self-Attention)</p>
        </div>
        <div class="flex items-center gap-2 flex-wrap">
          <span class="text-xs mono px-3 py-1.5 rounded-xl bg-slate-900 text-cyan-300 border border-slate-800">__BADGE__</span>
          <span class="text-xs mono px-3 py-1.5 rounded-xl bg-slate-900 text-amber-300 border border-slate-800">JPEG __JPEG__% • Blur __BLUR__px</span>
          <button onclick="scan()" class="px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-600 text-white text-xs font-semibold cursor-pointer">Scan Effect</button>
        </div>
      </div>

      <div class="glass rounded-2xl p-4 border-l-4 __BANNER_BORDER__ flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 class="text-sm font-bold text-white">__CONSENSUS_TITLE__</h3>
          <p class="text-xs text-slate-400 mt-0.5">__CONSENSUS_DESC__</p>
        </div>
        <button onclick="toggleAll()" class="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-cyan-300 border border-slate-700 cursor-pointer">Toggle All Heatmaps</button>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <!-- CNN Card -->
        <div class="glass rounded-2xl overflow-hidden flex flex-col">
          <div class="p-4 border-b border-slate-800 bg-slate-900/40 flex items-center justify-between">
            <div><h3 class="font-bold text-white">Model A: Custom ConvNet</h3><p class="text-xs text-slate-400">3-Block Local Feature Extractor</p></div>
            <span class="px-3 py-1 rounded-xl mono font-bold text-xs __VERDICT_CLS_C__">__VERDICT_C__</span>
          </div>
          <div class="p-5 space-y-4">
            <div class="relative aspect-[4/3] w-full rounded-xl overflow-hidden bg-slate-950 border border-slate-800">
              <div id="beam-c" class="beam hidden"></div>
              <img src="__IMG_IN__" class="w-full h-full object-contain" />
              <img id="cam-c" src="__IMG_CAM_C__" class="absolute inset-0 w-full h-full object-contain transition-opacity duration-300" />
              <button onclick="toggleOne('c')" id="btn-c" class="absolute bottom-3 right-3 px-3 py-1 rounded-lg bg-slate-950/90 border border-cyan-500/40 text-xs text-cyan-300 cursor-pointer">Grad-CAM: ON</button>
            </div>
            <div>
              <div class="flex justify-between text-xs mb-1"><span class="text-slate-400">Fake Probability</span><span class="mono font-bold text-base __TXT_CLS_C__">__FAKE_C__%</span></div>
              <div class="w-full h-2.5 rounded-full bg-slate-900 overflow-hidden"><div class="h-full __BAR_CLS_C__" style="width:__FAKE_C__%"></div></div>
            </div>
            <div class="grid grid-cols-3 gap-2 text-center">
              <div class="p-2 rounded-xl bg-slate-900/80 border border-slate-800"><p class="text-[10px] mono text-slate-500">LATENCY</p><p class="text-xs mono font-bold text-emerald-400">__MS_C__ ms</p></div>
              <div class="p-2 rounded-xl bg-slate-900/80 border border-slate-800"><p class="text-[10px] mono text-slate-500">TEST AUC</p><p class="text-xs mono font-bold text-slate-200">81.97%</p></div>
              <div class="p-2 rounded-xl bg-slate-900/80 border border-slate-800"><p class="text-[10px] mono text-slate-500">ACCURACY</p><p class="text-xs mono font-bold text-slate-200">73.34%</p></div>
            </div>
          </div>
        </div>

        <!-- ViT Card -->
        <div class="glass rounded-2xl overflow-hidden border border-cyan-500/30 flex flex-col">
          <div class="p-4 border-b border-slate-800 bg-slate-900/40 flex items-center justify-between">
            <div><h3 class="font-bold text-white">Model B: DeiT-Tiny (ViT)</h3><p class="text-xs text-slate-400">Global Multi-Head Self-Attention (Patch-16)</p></div>
            <span class="px-3 py-1 rounded-xl mono font-bold text-xs __VERDICT_CLS_V__">__VERDICT_V__</span>
          </div>
          <div class="p-5 space-y-4">
            <div class="relative aspect-[4/3] w-full rounded-xl overflow-hidden bg-slate-950 border border-slate-800">
              <div id="beam-v" class="beam hidden"></div>
              <img src="__IMG_IN__" class="w-full h-full object-contain" />
              <img id="cam-v" src="__IMG_CAM_V__" class="absolute inset-0 w-full h-full object-contain transition-opacity duration-300" />
              <button onclick="toggleOne('v')" id="btn-v" class="absolute bottom-3 right-3 px-3 py-1 rounded-lg bg-slate-950/90 border border-cyan-500/40 text-xs text-cyan-300 cursor-pointer">Attention Map: ON</button>
            </div>
            <div>
              <div class="flex justify-between text-xs mb-1"><span class="text-slate-400">Fake Probability</span><span class="mono font-bold text-base __TXT_CLS_V__">__FAKE_V__%</span></div>
              <div class="w-full h-2.5 rounded-full bg-slate-900 overflow-hidden"><div class="h-full __BAR_CLS_V__" style="width:__FAKE_V__%"></div></div>
            </div>
            <div class="grid grid-cols-3 gap-2 text-center">
              <div class="p-2 rounded-xl bg-slate-900/80 border border-slate-800"><p class="text-[10px] mono text-slate-500">LATENCY</p><p class="text-xs mono font-bold text-cyan-400">__MS_V__ ms</p></div>
              <div class="p-2 rounded-xl bg-slate-900/80 border border-slate-800"><p class="text-[10px] mono text-slate-500">TEST AUC</p><p class="text-xs mono font-bold text-emerald-400">99.96%</p></div>
              <div class="p-2 rounded-xl bg-slate-900/80 border border-slate-800"><p class="text-[10px] mono text-slate-500">ACCURACY</p><p class="text-xs mono font-bold text-emerald-400">98.88%</p></div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <section id="v-bench" class="hidden space-y-5">
      <h2 class="text-xl font-bold text-white">Quantitative Benchmark & Diagnostics (20,000 Unseen Test Faces)</h2>
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div class="glass rounded-2xl p-4"><h3 class="text-xs font-semibold text-slate-300 mb-2">ROC Curve Comparison</h3><img src="__IMG_ROC__" class="w-full rounded-xl" /></div>
        <div class="glass rounded-2xl p-4"><h3 class="text-xs font-semibold text-slate-300 mb-2">Confusion Matrices</h3><img src="__IMG_CM__" class="w-full rounded-xl" /></div>
        <div class="glass rounded-2xl p-4"><h3 class="text-xs font-semibold text-slate-300 mb-2">2D FFT Spectral Fingerprinting</h3><img src="__IMG_FFT__" class="w-full rounded-xl" /></div>
        <div class="glass rounded-2xl p-4"><h3 class="text-xs font-semibold text-slate-300 mb-2">Custom DCGAN Generated Faces</h3><img src="__IMG_DCGAN__" class="w-full rounded-xl" /></div>
      </div>
      <div class="glass rounded-2xl p-4"><h3 class="text-xs font-semibold text-slate-300 mb-2">Multi-Sample Grad-CAM Comparison</h3><img src="__IMG_GCAM__" class="w-full rounded-xl" /></div>
    </section>

    <section id="v-api" class="hidden space-y-5">
      <h2 class="text-xl font-bold text-white">Live Telemetry & PyTorch Specification</h2>
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <pre class="glass rounded-2xl p-4 text-xs mono text-slate-300 overflow-x-auto">from model_defs import CustomCNN, DeiTClassifier
cnn = CustomCNN(dropout_rate=0.3)
vit = DeiTClassifier(pretrained=False, drop_rate=0.2)</pre>
        <pre class="glass rounded-2xl p-4 text-xs mono text-slate-300 overflow-x-auto">{
  "jpeg_quality": __JPEG__,
  "gaussian_blur": __BLUR__,
  "custom_cnn": { "verdict": "__VERDICT_C__", "fake_prob": __FAKE_C__, "ms": __MS_C__ },
  "deit_tiny":  { "verdict": "__VERDICT_V__", "fake_prob": __FAKE_V__, "ms": __MS_V__ }
}</pre>
      </div>
    </section>
  </main>

  <script>
    lucide.createIcons();
    let showC = true, showV = true;
    function tab(t) {
      ['arena','bench','api'].forEach(x => {
        document.getElementById('v-'+x).classList.toggle('hidden', x !== t);
        document.getElementById('b-'+x).className = x === t
          ? 'px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 cursor-pointer'
          : 'px-3.5 py-1.5 rounded-lg text-xs font-semibold text-slate-400 hover:text-white cursor-pointer';
      });
    }
    function toggleOne(m) {
      if (m === 'c') { showC = !showC; document.getElementById('cam-c').style.opacity = showC ? '1' : '0'; document.getElementById('btn-c').textContent = 'Grad-CAM: ' + (showC ? 'ON' : 'OFF'); }
      else { showV = !showV; document.getElementById('cam-v').style.opacity = showV ? '1' : '0'; document.getElementById('btn-v').textContent = 'Attention Map: ' + (showV ? 'ON' : 'OFF'); }
    }
    function toggleAll() {
      const target = !(showC && showV);
      showC = !target; toggleOne('c');
      showV = !target; toggleOne('v');
    }
    function scan() {
      ['beam-c','beam-v'].forEach(id => document.getElementById(id).classList.remove('hidden'));
      setTimeout(() => ['beam-c','beam-v'].forEach(id => document.getElementById(id).classList.add('hidden')), 1400);
    }
  </script>
</body>
</html>"""

data = {
    "__BADGE__": badge,
    "__JPEG__": str(jpeg_q),
    "__BLUR__": f"{blur_r:.1f}",
    "__BANNER_BORDER__": "border-l-emerald-500" if agree else "border-l-amber-500",
    "__CONSENSUS_TITLE__": ("Model Consensus: Both Architectures Detect Manipulation" if is_fake_v else "Model Consensus: Both Architectures Verify Authenticity") if agree else "Architectural Divergence Detected Between CNN & ViT",
    "__CONSENSUS_DESC__": f"Custom CNN ({fake_c}% Fake) vs. DeiT-Tiny ({fake_v}% Fake) under JPEG {jpeg_q}% & Blur {blur_r:.1f}px.",
    "__IMG_IN__": pil_to_b64(face),
    "__IMG_CAM_C__": pil_to_b64(blend_heatmap(rgb_f, cam_c)),
    "__IMG_CAM_V__": pil_to_b64(blend_heatmap(rgb_f, cam_v)),
    "__VERDICT_C__": "FAKE" if is_fake_c else "REAL",
    "__VERDICT_CLS_C__": "bg-rose-500/15 text-rose-400 border border-rose-500/40" if is_fake_c else "bg-emerald-500/15 text-emerald-400 border border-emerald-500/40",
    "__TXT_CLS_C__": "text-rose-400" if is_fake_c else "text-emerald-400",
    "__BAR_CLS_C__": "bg-rose-500" if is_fake_c else "bg-emerald-500",
    "__FAKE_C__": str(fake_c),
    "__MS_C__": f"{ms_c:.1f}",
    "__VERDICT_V__": "FAKE" if is_fake_v else "REAL",
    "__VERDICT_CLS_V__": "bg-rose-500/15 text-rose-400 border border-rose-500/40" if is_fake_v else "bg-emerald-500/15 text-emerald-400 border border-emerald-500/40",
    "__TXT_CLS_V__": "text-rose-400" if is_fake_v else "text-emerald-400",
    "__BAR_CLS_V__": "bg-rose-500" if is_fake_v else "bg-emerald-500",
    "__FAKE_V__": str(fake_v),
    "__MS_V__": f"{ms_v:.1f}",
    "__IMG_ROC__": asset_to_b64("assets/roc_curve_comparison.png"),
    "__IMG_CM__": asset_to_b64("assets/confusion_matrices.png"),
    "__IMG_FFT__": asset_to_b64("assets/gan_fft_fingerprint.png"),
    "__IMG_DCGAN__": asset_to_b64("assets/dcgan_generated_samples.png"),
    "__IMG_GCAM__": asset_to_b64("assets/gradcam_comparison.png"),
}

final_html = HTML_TEMPLATE
for k, v in data.items():
    final_html = final_html.replace(k, v)

components.html(final_html, height=1150, scrolling=True)
