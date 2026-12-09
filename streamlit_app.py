import io
import os
import urllib.request
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torchvision import transforms
from model_defs import CustomCNN, DeiTClassifier

# ==============================================================================
# 1. إعدادات الصفحة والتنسيق البصري المخصص (Custom Dark-Teal UI)
# ==============================================================================
st.set_page_config(
    page_title="Deepfake Forensics AI | ViT vs CNN",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* تحسين الخلفية والخطوط العامة */
    .stApp {
        background-color: #0B0F17;
        color: #E2E8F0;
    }
    /* بطاقة الترويسة الرئيسية */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #112A32 60%, #0D3B3E 100%);
        border: 1px solid rgba(16, 158, 146, 0.35);
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #94A3B8;
        margin: 0 0 0.85rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .tech-badge {
        background: rgba(16, 158, 146, 0.16);
        color: #2DD4BF;
        border: 1px solid rgba(45, 212, 191, 0.35);
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    /* بطاقات نتائج النماذج */
    .verdict-card {
        background-color: #131926;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        border: 1px solid #1E293B;
        margin-bottom: 0.6rem;
    }
    .verdict-card.fake {
        border-left: 5px solid #EF4444;
    }
    .verdict-card.real {
        border-left: 5px solid #10B981;
    }
    .model-tag {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .verdict-text-fake {
        font-size: 1.45rem;
        font-weight: 800;
        color: #F87171;
        margin: 0.1rem 0;
    }
    .verdict-text-real {
        font-size: 1.45rem;
        font-weight: 800;
        color: #34D399;
        margin: 0.1rem 0;
    }
    .prob-sub {
        font-size: 0.86rem;
        color: #CBD5E1;
        margin-top: 0.35rem;
    }
    /* تحسين مظهر التبويبات */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #131926;
        padding: 6px;
        border-radius: 10px;
        border: 1px solid #1E293B;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        background-color: #109E92 !important;
        color: #FFFFFF !important;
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
# 2. محرك التفسير البصري (Grad-CAM) والتحليل الطيفي الحي (2D FFT)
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
        logits = self.model(input_tensor)
        prob_real = torch.sigmoid(logits).item()

        score = -logits.sum() if prob_real < 0.5 else logits.sum()
        score.backward()

        acts = self._to_spatial(self.activations) if self.is_vit else self.activations
        grads = self._to_spatial(self.gradients) if self.is_vit else self.gradients

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, prob_real


def blend_heatmap(rgb_float: np.ndarray, cam_mask: np.ndarray, alpha: float = 0.45, cmap_name: str = "jet") -> np.ndarray:
    heatmap = plt.get_cmap(cmap_name)(cam_mask)[..., :3].astype(np.float32)
    blended = np.clip(rgb_float * (1.0 - alpha) + heatmap * alpha, 0.0, 1.0)
    return (blended * 255).astype(np.uint8)


def compute_live_fft(pil_img: Image.Image) -> np.ndarray:
    """حساب طيف الترددات ثنائي الأبعاد (2D FFT) للصورة المدخلة لكشف البصمة الطيفية."""
    gray = np.asarray(pil_img.convert("L"), dtype=np.float32)
    f_shift = np.fft.fftshift(np.fft.fft2(gray))
    mag = 20.0 * np.log(np.abs(f_shift) + 1e-8)
    mag_norm = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    colored = plt.get_cmap("inferno")(mag_norm)[..., :3]
    return (colored * 255).astype(np.uint8)


def build_diagnostic_strip(img_in: Image.Image, deit_cam: np.ndarray, cnn_cam: np.ndarray, fft_img: np.ndarray) -> bytes:
    """دمج الصور الأربع في لوحة تشخيصية واحدة قابلة للتحميل."""
    panels = [
        np.array(img_in),
        deit_cam,
        cnn_cam,
        fft_img,
    ]
    strip = np.concatenate(panels, axis=1)
    buf = io.BytesIO()
    Image.fromarray(strip).save(buf, format="PNG")
    return buf.getvalue()


# ==============================================================================
# 3. تحميل النماذج وكاشف الوجوه وتخزينهما في الذاكرة المؤقتة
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


def detect_and_crop_face(pil_img: Image.Image, margin: float = 0.25):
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
            return Image.fromarray(img_np[y1:y2, x1:x2]).resize((224, 224)), f"Face detected & cropped ({w}×{h} px)"

    w_img, h_img = rgb_pil.size
    side = min(w_img, h_img)
    left, top = (w_img - side) // 2, (h_img - side) // 2
    cropped = rgb_pil.crop((left, top, left + side, top + side)).resize((224, 224))
    return cropped, "Center square crop applied (224×224)"


def apply_social_media_degradation(pil_img: Image.Image, jpeg_quality: int, blur_radius: float):
    img = pil_img
    applied = []
    if jpeg_quality < 100:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        applied.append(f"JPEG Q={jpeg_quality}")
    if blur_radius > 0.0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        applied.append(f"Gaussian Blur r={blur_radius:.1f}")
    return img, (" + ".join(applied) if applied else "Clean (Uncompressed)")


# ==============================================================================
# 4. الشريط الجانبي (إعدادات المعالجة + محاكي التشويه + تخصيص الخرائط)
# ==============================================================================
with st.sidebar:
    st.markdown("## ⚙️ Forensic Controls")

    st.markdown("**1. Face Preprocessing**")
    auto_crop = st.toggle(
        "Auto-Detect & Crop Face",
        value=True,
        help="Detects the largest face and adds a 25% margin to match FFHQ training framing.",
    )

    st.divider()
    st.markdown("**2. Social Media Stress-Test Simulator**")
    st.caption("Simulate platform compression & blur to compare ViT vs. CNN robustness in real time:")
    jpeg_q = st.slider("JPEG Compression Quality", min_value=20, max_value=100, value=100, step=5)
    blur_rad = st.slider("Gaussian Blur Radius", min_value=0.0, max_value=3.0, value=0.0, step=0.5)

    st.divider()
    st.markdown("**3. Grad-CAM Visualization**")
    cam_alpha = st.slider("Heatmap Opacity", min_value=0.15, max_value=0.80, value=0.45, step=0.05)
    cam_cmap = st.selectbox("Colormap Palette", ["jet", "inferno", "magma", "viridis"], index=0)

    st.divider()
    st.markdown("### 📊 Benchmark Summary")
    st.markdown(
        """
        - **🏆 DeiT-tiny (ViT):** `99.96%` ROC-AUC
        - **📊 Custom CNN:** `81.97%` ROC-AUC
        - **🗂️ Test Dataset:** `20,000` Faces
        """
    )
    st.caption("Engineered by **Ridha Louze**")


# ==============================================================================
# 5. الترويسة الرئيسية والتبويبات التفاعلية
# ==============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🛡️ Deepfake Face Forensics & Explainable AI</div>
        <div class="hero-sub">
            Comparative Computer Vision System: Local Convolutions (<b>Custom CNN</b>) vs. Global Self-Attention (<b>DeiT-tiny ViT</b>)
        </div>
        <div class="badge-row">
            <span class="tech-badge">🏆 DeiT-tiny: 99.96% ROC-AUC</span>
            <span class="tech-badge">🧠 Grad-CAM Explainability</span>
            <span class="tech-badge">📡 Live 2D FFT Spectral Analysis</span>
            <span class="tech-badge">🧪 Social Media Robustness Simulator</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_detect, tab_bench, tab_forensics = st.tabs([
    "🔍 Live Deepfake Detector",
    "📊 Benchmark & Architecture",
    "🧬 Spectral Forensics & DCGAN",
])

# ------------------------------------------------------------------------------
# التبويب الأول: الفحص التفاعلي الحي
# ------------------------------------------------------------------------------
with tab_detect:
    input_mode = st.radio(
        "Select Input Source:",
        ["📁 Upload Portrait / Face Image", "📸 Capture via Webcam"],
        horizontal=True,
    )

    raw_image = None
    if input_mode == "📁 Upload Portrait / Face Image":
        uploaded_file = st.file_uploader(
            "Drop a face image here (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            raw_image = Image.open(uploaded_file)
    else:
        cam_file = st.camera_input("Take a snapshot to test authenticity")
        if cam_file is not None:
            raw_image = Image.open(cam_file)

    if raw_image is None:
        st.info("👆 Upload an image or use your webcam above to inspect model predictions, Grad-CAM attention maps, and 2D FFT frequency spectra.")
    else:
        with st.spinner("Running dual-model inference, Grad-CAM gradients, and 2D FFT spectral transform..."):
            if auto_crop:
                cropped_pil, crop_status = detect_and_crop_face(raw_image)
            else:
                cropped_pil = raw_image.convert("RGB").resize((224, 224))
                crop_status = "Auto-crop disabled (224×224)"

            processed_pil, deg_status = apply_social_media_degradation(cropped_pil, jpeg_q, blur_rad)

            rgb_float = np.float32(processed_pil) / 255.0
            tensor_in = eval_transform(processed_pil).unsqueeze(0).to(DEVICE)

            cam_cnn_mask, p_real_cnn = ui_cnn_cam(tensor_in)
            cam_deit_mask, p_real_deit = ui_deit_cam(tensor_in)

            heatmap_deit = blend_heatmap(rgb_float, cam_deit_mask, alpha=cam_alpha, cmap_name=cam_cmap)
            heatmap_cnn = blend_heatmap(rgb_float, cam_cnn_mask, alpha=cam_alpha, cmap_name=cam_cmap)
            fft_spectrum = compute_live_fft(processed_pil)

        st.caption(f"**Pipeline Status:** {crop_status}  •  **Condition:** {deg_status}")

        # بطاقات النتائج جنباً إلى جنب
        col_vit, col_cnn = st.columns(2)

        with col_vit:
            p_fake_deit = 1.0 - p_real_deit
            is_fake_deit = p_fake_deit >= 0.5
            card_cls = "fake" if is_fake_deit else "real"
            verdict_cls = "verdict-text-fake" if is_fake_deit else "verdict-text-real"
            verdict_str = "🚨 FAKE (AI-Generated)" if is_fake_deit else "✅ REAL (Authentic)"
            conf_deit = p_fake_deit if is_fake_deit else p_real_deit

            st.markdown(
                f"""
                <div class="verdict-card {card_cls}">
                    <div class="model-tag">🏆 DeiT-tiny Vision Transformer (99.96% Test AUC)</div>
                    <div class="{verdict_cls}">{verdict_str}</div>
                    <div class="prob-sub">
                        Confidence: <b>{conf_deit*100:.2f}%</b> &nbsp;|&nbsp;
                        Fake: <b>{p_fake_deit*100:.2f}%</b> &nbsp;•&nbsp; Real: <b>{p_real_deit*100:.2f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(max(0.0, min(1.0, float(conf_deit))))

        with col_cnn:
            p_fake_cnn = 1.0 - p_real_cnn
            is_fake_cnn = p_fake_cnn >= 0.5
            card_cls_c = "fake" if is_fake_cnn else "real"
            verdict_cls_c = "verdict-text-fake" if is_fake_cnn else "verdict-text-real"
            verdict_str_c = "🚨 FAKE (AI-Generated)" if is_fake_cnn else "✅ REAL (Authentic)"
            conf_cnn = p_fake_cnn if is_fake_cnn else p_real_cnn

            st.markdown(
                f"""
                <div class="verdict-card {card_cls_c}">
                    <div class="model-tag">📊 Custom CNN Baseline (81.97% Test AUC)</div>
                    <div class="{verdict_cls_c}">{verdict_str_c}</div>
                    <div class="prob-sub">
                        Confidence: <b>{conf_cnn*100:.2f}%</b> &nbsp;|&nbsp;
                        Fake: <b>{p_fake_cnn*100:.2f}%</b> &nbsp;•&nbsp; Real: <b>{p_real_cnn*100:.2f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(max(0.0, min(1.0, float(conf_cnn))))

        st.markdown("#### 🧠 Multi-Modal Visual Diagnostics")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            st.image(processed_pil, caption="1. Model Input (224×224)", use_container_width=True)
        with p2:
            st.image(heatmap_deit, caption="2. DeiT-tiny Grad-CAM (Global)", use_container_width=True)
        with p3:
            st.image(heatmap_cnn, caption="3. Custom CNN Grad-CAM (Local)", use_container_width=True)
        with p4:
            st.image(fft_spectrum, caption="4. Live 2D FFT Spectrum", use_container_width=True)

        strip_bytes = build_diagnostic_strip(processed_pil, heatmap_deit, heatmap_cnn, fft_spectrum)
        st.download_button(
            label="⬇️ Download 4-Panel Diagnostic Strip (PNG)",
            data=strip_bytes,
            file_name="deepfake_forensic_analysis.png",
            mime="image/png",
        )

# ------------------------------------------------------------------------------
# التبويب الثاني: نتائج الاختبار الكمي والمقارنة المعمارية
# ------------------------------------------------------------------------------
with tab_bench:
    st.subheader("📈 Unseen Test Set Evaluation (20,000 Balanced Faces)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("DeiT-tiny ROC-AUC", "99.96%", "+17.99% vs CNN")
    m2.metric("DeiT-tiny Accuracy", "98.88%", "+25.54% vs CNN")
    m3.metric("DeiT-tiny Recall", "99.51%", "+32.61% vs CNN")
    m4.metric("DeiT-tiny F1-Score", "98.89%", "+27.38% vs CNN")

    st.markdown(
        """
        | Model Architecture | Paradigm | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC (%) |
        | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
        | **Custom CNN (Baseline)** | 3-Block Local Convolutions | 73.34% | 76.80% | 66.90% | 71.51% | 81.97% |
        | **DeiT-tiny (`patch16_224`)** | Global Multi-Head Self-Attention | **98.88%** | **98.27%** | **99.51%** | **98.89%** | **99.96%** |
        """
    )

    st.divider()
    b_col1, b_col2 = st.columns(2)
    with b_col1:
        if os.path.exists("assets/roc_curve_comparison.png"):
            st.image("assets/roc_curve_comparison.png", caption="ROC Curve Comparison (20,000 Test Faces)", use_container_width=True)
    with b_col2:
        if os.path.exists("assets/confusion_matrices.png"):
            st.image("assets/confusion_matrices.png", caption="Confusion Matrices: Custom CNN vs. DeiT-tiny", use_container_width=True)

    if os.path.exists("assets/gradcam_comparison.png"):
        st.image("assets/gradcam_comparison.png", caption="Explainable AI: Grad-CAM Attention Comparison Across Test Samples", use_container_width=True)

# ------------------------------------------------------------------------------
# التبويب الثالث: التحليل الطيفي (2D FFT) وتوليد DCGAN
# ------------------------------------------------------------------------------
with tab_forensics:
    st.subheader("🧬 Frequency-Domain GAN Fingerprinting & Adversarial Synthesis")
    st.markdown(
        """
        Generative Adversarial Networks (**StyleGAN**) rely on transposed convolutions (`ConvTranspose2d`) for upsampling,
        which introduce periodic **checkerboard artifacts** in the high-frequency domain. Computing the average **2D Fast Fourier Transform (FFT)**
        across 500 real vs. synthetic faces isolates this distinctive spectral signature.
        """
    )

    if os.path.exists("assets/gan_fft_fingerprint.png"):
        st.image("assets/gan_fft_fingerprint.png", caption="2D FFT Spectral Fingerprint (N=500 Real vs. StyleGAN Faces)", use_container_width=True)

    st.divider()
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        if os.path.exists("assets/dcgan_generated_samples.png"):
            st.image("assets/dcgan_generated_samples.png", caption="Synthetic Faces Generated by Custom DCGAN Module", use_container_width=True)
    with f_col2:
        if os.path.exists("assets/dataset_samples.png"):
            st.image("assets/dataset_samples.png", caption="140k Dataset Inspection: FFHQ (Real) vs. StyleGAN (Fake)", use_container_width=True)
