---
title: Deepfake Face Detection (CNN vs DeiT-tiny)
emoji: 🛡️
colorFrom: teal
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# 🛡️ End-to-End Deepfake Face Detection System

[![Live Demo](https://img.shields.io/badge/🚀_Live_Interactive_Demo-Streamlit_Cloud-FF4B4B?style=for-the-badge)](https://deepfake-face-detection-vit-vs-cnn.streamlit.app)


**Author:** Ridha Louze  
**Core Stack:** PyTorch, `timm` (DeiT-tiny), OpenCV, Gradio, Docker  
**Dataset:** 140k Real and Fake Faces (70k FFHQ Real + 70k StyleGAN Synthetic)

---

## 📌 Executive Overview
This project benchmarks **local pixel-level feature extraction (Custom CNN)** against **global multi-head self-attention (DeiT-tiny Vision Transformer)** for synthetic face detection, supported by **2D FFT Spectral Fingerprinting**, a custom **DCGAN Adversarial Synthesis module**, and **Explainable AI (Grad-CAM)**.

---

## 📊 Quantitative Evaluation on Unseen Test Set (20,000 Faces)

| Model                 |   Accuracy (%) |   Precision (%) |   Recall (%) |   F1-Score (%) |   ROC-AUC (%) |
|:----------------------|---------------:|----------------:|-------------:|---------------:|--------------:|
| Custom CNN (Baseline) |          73.34 |           76.80 |        66.90 |          71.51 |         81.97 |
| DeiT-tiny (ViT)       |          98.88 |           98.27 |        99.51 |          98.89 |         99.96 |

---

## 🔬 Visual Diagnostics & Explainable AI

### 1. ROC Curve & Confusion Matrices
![ROC Curve Comparison](assets/roc_curve_comparison.png)
![Confusion Matrices](assets/confusion_matrices.png)

### 2. Explainable AI: Grad-CAM Visual Attention
![Grad-CAM Comparison](assets/gradcam_comparison.png)

### 3. Spectral Fingerprinting (2D FFT) & Custom DCGAN Synthesis
![GAN FFT Fingerprint](assets/gan_fft_fingerprint.png)
![DCGAN Generated Samples](assets/dcgan_generated_samples.png)

### 4. Dataset Inspection
![Dataset Samples](assets/dataset_samples.png)
