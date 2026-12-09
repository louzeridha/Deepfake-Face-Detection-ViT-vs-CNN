import os
import urllib.request
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from model_defs import CustomCNN, DeiTClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# تحميل الأوزان المدربة
cnn_model = CustomCNN(dropout_rate=0.3).to(DEVICE)
cnn_model.load_state_dict(torch.load("weights/custom_cnn_best.pth", map_location=DEVICE))
cnn_model.eval()

deit_model = DeiTClassifier(pretrained=False, drop_rate=0.2).to(DEVICE)
deit_model.load_state_dict(torch.load("weights/deit_tiny_best.pth", map_location=DEVICE))
deit_model.eval()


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


last_conv = [m for m in cnn_model.modules() if isinstance(m, nn.Conv2d)][-1]
ui_cnn_cam = PurePyTorchGradCAM(cnn_model, last_conv, is_vit=False)
ui_deit_cam = PurePyTorchGradCAM(deit_model, deit_model.model.blocks[-1].norm1, is_vit=True)

# تهيئة كاشف الوجوه مع مسار بديل آمن
USE_CV2_FACE = False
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
        face_cascade = cv2.CascadeClassifier(xml_path)
        if not face_cascade.empty():
            USE_CV2_FACE = True
except Exception:
    USE_CV2_FACE = False


def detect_and_crop_face(pil_img: Image.Image, margin: float = 0.25):
    rgb_pil = pil_img.convert("RGB")
    img_np = np.array(rgb_pil)

    if USE_CV2_FACE:
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            pad_w, pad_h = int(w * margin), int(h * margin)
            x1, y1 = max(0, x - pad_w), max(0, y - pad_h)
            x2, y2 = min(img_np.shape[1], x + w + pad_w), min(img_np.shape[0], y + h + pad_h)
            return Image.fromarray(img_np[y1:y2, x1:x2]).resize((224, 224)), f"Face detected & cropped ({w}x{h} px)."

    w_img, h_img = rgb_pil.size
    side = min(w_img, h_img)
    left, top = (w_img - side) // 2, (h_img - side) // 2
    cropped = rgb_pil.crop((left, top, left + side, top + side)).resize((224, 224))
    return cropped, "Center square crop applied (224x224)."


def analyze_image(input_image: Image.Image, auto_crop: bool):
    if input_image is None:
        return None, None, None, {}, {}, "Please upload an image."

    if auto_crop:
        processed_pil, status = detect_and_crop_face(input_image)
    else:
        processed_pil = input_image.convert("RGB").resize((224, 224))
        status = "Auto-crop disabled — analyzed input directly (224x224)."

    rgb_float = np.float32(processed_pil) / 255.0
    tensor_in = eval_transform(processed_pil).unsqueeze(0).to(DEVICE)

    cam_cnn_mask, p_real_cnn = ui_cnn_cam(tensor_in)
    cam_deit_mask, p_real_deit = ui_deit_cam(tensor_in)

    cnn_scores = {"Fake (AI-Generated)": round(1.0 - p_real_cnn, 4), "Real (Authentic)": round(p_real_cnn, 4)}
    deit_scores = {"Fake (AI-Generated)": round(1.0 - p_real_deit, 4), "Real (Authentic)": round(p_real_deit, 4)}

    cam_cnn = blend_heatmap(rgb_float, cam_cnn_mask)
    cam_deit = blend_heatmap(rgb_float, cam_deit_mask)

    return processed_pil, cam_cnn, cam_deit, deit_scores, cnn_scores, status


with gr.Blocks(title="Deepfake Face Detection") as demo:
    gr.Markdown(
        """
        # 🛡️ End-to-End Deepfake Face Detection System
        **Comparative Computer Vision Pipeline:** Custom CNN (Baseline) vs. **DeiT-tiny Vision Transformer** with Explainable AI (**Grad-CAM**).
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="pil", label="Upload Face Image")
            auto_crop_chk = gr.Checkbox(value=True, label="Auto-Detect & Crop Face (Recommended for full photos)")
            run_btn = gr.Button("🔍 Analyze Image", variant="primary")
            status_box = gr.Textbox(label="Preprocessing Status", interactive=False)

        with gr.Column(scale=2):
            with gr.Row():
                out_cropped = gr.Image(label="1. Model Input (224x224)")
                out_cam_deit = gr.Image(label="2. DeiT-tiny Grad-CAM (Global Attention)")
                out_cam_cnn = gr.Image(label="3. Custom CNN Grad-CAM (Local Features)")
            with gr.Row():
                out_lbl_deit = gr.Label(num_top_classes=2, label="🏆 DeiT-tiny (ViT) [99.96% Test ROC-AUC]")
                out_lbl_cnn = gr.Label(num_top_classes=2, label="📊 Custom CNN [81.97% Test ROC-AUC]")

    run_btn.click(
        fn=analyze_image,
        inputs=[img_input, auto_crop_chk],
        outputs=[out_cropped, out_cam_cnn, out_cam_deit, out_lbl_deit, out_lbl_cnn, status_box],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
