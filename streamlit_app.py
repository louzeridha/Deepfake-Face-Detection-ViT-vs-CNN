import os
import urllib.request
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from model_defs import CustomCNN, DeiTClassifier

# 1. إعدادات الصفحة الرئيسية
st.set_page_config(
    page_title="Deepfake Face Detection AI",
    page_icon="🛡️",
    layout="wide",
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# 2. محرك التفسير البصري (Pure PyTorch Grad-CAM)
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


def blend_heatmap(rgb_float: np.ndarray, cam_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heatmap = plt.get_cmap("jet")(cam_mask)[..., :3].astype(np.float32)
    blended = np.clip(rgb_float * (1.0 - alpha) + heatmap * alpha, 0.0, 1.0)
    return (blended * 255).astype(np.uint8)


# 3. تحميل النماذج وتخزينها في الذاكرة المؤقتة للخادم (تُحمّل مرة واحدة فقط)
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
            return Image.fromarray(img_np[y1:y2, x1:x2]).resize((224, 224)), f"✅ Face detected & cropped ({w}×{h} px)."

    w_img, h_img = rgb_pil.size
    side = min(w_img, h_img)
    left, top = (w_img - side) // 2, (h_img - side) // 2
    cropped = rgb_pil.crop((left, top, left + side, top + side)).resize((224, 224))
    return cropped, "ℹ️ Center square crop applied (224×224)."


# 4. الشريط الجانبي (إعدادات التحليل وملخص الأداء)
with st.sidebar:
    st.header("⚙️ Detection Settings")
    auto_crop = st.checkbox(
        "Auto-Detect & Crop Face",
        value=True,
        help="Recommended for full portrait photos. Disable if the image is already a cropped face.",
    )
    st.divider()
    st.subheader("📊 Test Benchmark (20k Faces)")
    st.markdown(
        """
        - **🏆 DeiT-tiny (ViT):** `99.96%` ROC-AUC (`98.88%` Acc)
        - **📊 Custom CNN:** `81.97%` ROC-AUC (`73.34%` Acc)
        """
    )
    st.caption("Built by Ridha Louze • PyTorch, timm & Grad-CAM")


# 5. الواجهة الرئيسية للتطبيق
st.title("🛡️ End-to-End Deepfake Face Detection System")
st.markdown(
    "**Comparative Computer Vision Pipeline:** Custom CNN (Baseline) vs. **DeiT-tiny Vision Transformer** with Explainable AI (**Grad-CAM**)."
)

uploaded_file = st.file_uploader(
    "Upload a portrait or face image (JPG, PNG, WEBP)",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    raw_image = Image.open(uploaded_file)

    with st.spinner("Analyzing facial features & generating Grad-CAM attention maps..."):
        if auto_crop:
            processed_pil, status_msg = detect_and_crop_face(raw_image)
        else:
            processed_pil = raw_image.convert("RGB").resize((224, 224))
            status_msg = "ℹ️ Auto-crop disabled — analyzed input directly (224×224)."

        rgb_float = np.float32(processed_pil) / 255.0
        tensor_in = eval_transform(processed_pil).unsqueeze(0).to(DEVICE)

        cam_cnn_mask, p_real_cnn = ui_cnn_cam(tensor_in)
        cam_deit_mask, p_real_deit = ui_deit_cam(tensor_in)

        heatmap_cnn = blend_heatmap(rgb_float, cam_cnn_mask)
        heatmap_deit = blend_heatmap(rgb_float, cam_deit_mask)

    st.info(status_msg)

    # عرض نتائج التنبؤ جنباً إلى جنب
    st.subheader("🔍 Model Predictions")
    pred_col1, pred_col2 = st.columns(2)

    with pred_col1:
        p_fake_deit = 1.0 - p_real_deit
        is_fake_deit = p_fake_deit >= 0.5
        verdict_deit = "🚨 FAKE (AI-Generated)" if is_fake_deit else "✅ REAL (Authentic)"
        conf_deit = p_fake_deit if is_fake_deit else p_real_deit
        st.metric(
            label="🏆 DeiT-tiny Vision Transformer (99.96% AUC)",
            value=verdict_deit,
            delta=f"{conf_deit * 100:.2f}% Confidence",
            delta_color="inverse" if is_fake_deit else "normal",
        )
        st.progress(max(0.0, min(1.0, float(conf_deit))))
        st.caption(f"Fake Probability: **{p_fake_deit*100:.2f}%** | Real Probability: **{p_real_deit*100:.2f}%**")

    with pred_col2:
        p_fake_cnn = 1.0 - p_real_cnn
        is_fake_cnn = p_fake_cnn >= 0.5
        verdict_cnn = "🚨 FAKE (AI-Generated)" if is_fake_cnn else "✅ REAL (Authentic)"
        conf_cnn = p_fake_cnn if is_fake_cnn else p_real_cnn
        st.metric(
            label="📊 Custom CNN Baseline (81.97% AUC)",
            value=verdict_cnn,
            delta=f"{conf_cnn * 100:.2f}% Confidence",
            delta_color="inverse" if is_fake_cnn else "normal",
        )
        st.progress(max(0.0, min(1.0, float(conf_cnn))))
        st.caption(f"Fake Probability: **{p_fake_cnn*100:.2f}%** | Real Probability: **{p_real_cnn*100:.2f}%**")

    st.divider()

    # عرض الصور والخرائط الحرارية
    st.subheader("🧠 Explainable AI: Visual Attention Comparison (Grad-CAM)")
    img_col1, img_col2, img_col3 = st.columns(3)
    with img_col1:
        st.image(processed_pil, caption="1. Model Input (224×224)", use_container_width=True)
    with img_col2:
        st.image(heatmap_deit, caption="2. DeiT-tiny Grad-CAM (Global Attention)", use_container_width=True)
    with img_col3:
        st.image(heatmap_cnn, caption="3. Custom CNN Grad-CAM (Local Features)", use_container_width=True)

# قسم عرض الرسوم البيانية التشخيصية من مجلد assets
with st.expander("📈 View Offline Benchmark & Spectral Diagnostics (20,000 Test Faces)"):
    diag_col1, diag_col2 = st.columns(2)
    if os.path.exists("assets/roc_curve_comparison.png"):
        diag_col1.image("assets/roc_curve_comparison.png", caption="ROC Curve Comparison", use_container_width=True)
    if os.path.exists("assets/confusion_matrices.png"):
        diag_col2.image("assets/confusion_matrices.png", caption="Confusion Matrices", use_container_width=True)
    if os.path.exists("assets/gradcam_comparison.png"):
        st.image("assets/gradcam_comparison.png", caption="Test Set Grad-CAM Attention Maps", use_container_width=True)
