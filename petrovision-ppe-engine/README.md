<div align="center">

<!-- 🔥 DYNAMIC HEADER BANNER 🔥 -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=005571&height=250&section=header&text=PetroVision%20360&fontSize=70&fontAlignY=35&desc=PPE%20Detection%20Microservice%20%7C%20Transformer%20Vision&descAlignY=55&descSize=22&fontColor=ffffff&animation=twinkling" width="100%">

<h3 align="center">Total Compliance in Milliseconds.</h3>

<p align="center">
  <img src="https://img.shields.io/badge/SYSTEM-PPE_MICROSERVICE-005571?style=for-the-badge" />
  <img src="https://img.shields.io/badge/MODELS-RT--DETR_%26_CLIP-EE4C2C?style=for-the-badge" />
  <img src="https://img.shields.io/badge/AI_PROCESSING-30+_FPS-4c1?style=for-the-badge" />
  <img src="https://img.shields.io/badge/LATENCY-%3C_100_MS-e05d44?style=for-the-badge" />
  <img src="https://img.shields.io/badge/STREAMING-WEBSOCKETS-blueviolet?style=for-the-badge" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-005571?style=flat-square&logo=fastapi" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" />
</p>

[![Architect](https://img.shields.io/badge/Architect-Mohamed_Salama-blue?style=flat-square&logo=github)](https://github.com/m7hamedsalama)
[![Status](https://img.shields.io/badge/Status-Production_Ready-success?style=flat-square)]()

---

<!-- 🔥 DEMO PLACEHOLDER 🔥 -->
### 🎥 Live Inference Demo
> *WebSocket streaming achieving zero-latency rendering directly from the HPC cluster.*
<p align="center">
  <img src="https://placehold.co/800x400/005571/FFFFFF/png?text=Live+WebSocket+Stream+Demo+(GIF)\nRT-DETR+%2B+CLIP+in+Action&font=Montserrat" width="800" style="border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.2);">
</p>

</div>

---

## 📖 Engine Overview

The **PPE Detection Engine** is the flagship microservice of the **PetroVision 360** industrial ecosystem. Engineered for high-risk environments, this engine abandons traditional CNNs in favor of a cutting-edge **Transformer-based Vision Architecture**. 

By combining **RT-DETR** for state-of-the-art bounding box localization and OpenAI's **CLIP** for zero-shot semantic validation, this engine achieves unprecedented accuracy in identifying Personal Protective Equipment (Helmets, High-Visibility Vests, Gloves) under severe industrial conditions—all while maintaining ultra-low latency via WebSocket streaming.

---

## ✨ The Vision Stack

| Technology | Role in Pipeline | Why We Use It |
| :--- | :--- | :--- |
| **🎯 RT-DETR** | **Localization & Detection** | Replaces YOLO. Eliminates NMS (Non-Maximum Suppression) bottlenecks, providing end-to-end detection with superior accuracy in crowded scenes. |
| **🧠 CLIP** | **Semantic Validation** | Acts as the verification layer. Performs zero-shot classification (e.g., verifying "Safety Goggle" vs "Normal Glasses") on cropped ROIs without retraining. |
| **⚡ WebSockets** | **Bidirectional Streaming** | Abandons HTTP overhead. Maintains a persistent, stateful connection for raw frame ingestion and instant alert broadcasting. |
| **🐳 Docker** | **HPC Containerization** | Encapsulates the entire CUDA/PyTorch runtime, ensuring flawless execution on remote High-Performance Computing clusters. |

---

## 🧩 AI Processing Pipeline

 
