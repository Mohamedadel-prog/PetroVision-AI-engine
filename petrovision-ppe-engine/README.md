<div align="center">
 
# 👷‍♂️ PetroVision 360: PPE Detection Engine 🚧

<h3 align="center">Total Compliance in Milliseconds</h3>

<p align="center">
  <!-- Custom Badges Matching Your Design -->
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

</div>

---

## 📖 Overview

The **PPE Detection Engine** is the flagship microservice of the **PetroVision 360** industrial ecosystem. Engineered for high-risk environments, this engine abandons traditional CNNs in favor of a cutting-edge **Transformer-based Vision Architecture**. 

By combining **RT-DETR** (Real-Time DEtection TRansformer) for state-of-the-art bounding box localization and OpenAI's **CLIP** for zero-shot semantic validation, this engine achieves unprecedented accuracy in identifying Personal Protective Equipment (Helmets, High-Visibility Vests, Gloves) under severe industrial conditions—all while maintaining ultra-low latency via WebSocket streaming.

---

## ✨ Cutting-Edge AI Architecture

- **🎯 RT-DETR (Real-Time DEtection TRansformer):** 
  Replaces traditional YOLO models to eliminate NMS (Non-Maximum Suppression) bottlenecks. Provides end-to-end object detection with superior accuracy in crowded industrial scenes and overlapping worker formations.
- **🧠 CLIP (Contrastive Language-Image Pretraining):** 
  Acts as the semantic verification layer. Once RT-DETR isolates a region of interest, CLIP performs zero-shot validation (e.g., verifying if the detected object is semantically a "Safety Goggle" vs "Normal Glasses") without requiring extensive retraining.
- **⚡ Bidirectional WebSocket Streaming:** 
  Maintains a persistent, stateful connection between the camera/backend and the AI engine. Delivers **30+ FPS** processing with sub-100ms latency.
- **🐳 Enterprise Containerization:** 
  Fully Dockerized for High-Performance Computing (HPC) and isolated GPU scaling.

---

## 🧩 AI Processing Pipeline

 
