<div align="center">

# 👷‍♂️ PetroVision 360: PPE Detection Engine 🚧

**An Enterprise-Grade AI Engine for Real-Time Personal Protective Equipment (PPE) Compliance**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/WebSocket-010101?style=for-the-badge&logo=socket.io&logoColor=white" />
</p>

[![Maintainer](https://img.shields.io/badge/Architect-Mohamed_Salama-blue?style=flat-square&logo=github)](https://github.com/m7hamedsalama)
[![Status](https://img.shields.io/badge/Status-Production_Ready-success?style=flat-square)]()
[![Architecture](https://img.shields.io/badge/Architecture-Microservice-orange?style=flat-square)]()

</div>

---

## 📖 Overview

The **PPE Detection Engine** is a core microservice of the **PetroVision 360** ecosystem. Designed specifically for high-risk industrial environments (e.g., oil rigs, construction sites), this AI-powered engine processes live camera feeds in real-time to detect whether workers are wearing essential Personal Protective Equipment (Helmets, Vests, Goggles, etc.).

Built with a focus on **Ultra-Low Latency** and **Scalability**, it leverages state-of-the-art Computer Vision models deployed via isolated Docker containers, making it ready for High-Performance Computing (HPC) environments.

---

## ✨ Key Features

- **⚡ Real-Time Bidirectional Streaming:** Utilizes `WebSockets` for persistent, two-way communication between the backend and the AI engine. No HTTP overhead, ensuring smooth 30+ FPS video processing.
- **🧠 Advanced Vision AI:** Powered by optimized PyTorch/YOLO models for high-accuracy object detection in complex, low-light industrial environments.
- **🏗️ Microservices Architecture:** Fully isolated engine. Can be scaled independently from the main backend or other AI features (e.g., Fall Detection).
- **🐳 Dockerized Environment:** Painless deployment. Encapsulates all CUDA, PyTorch, and OpenCV dependencies inside a lightweight container.
- **🛡️ Clean Architecture:** Strictly modular directory structure for maintainability and separation of concerns (Routers, Services, Models).

---

## 🧩 System Architecture

```mermaid
graph LR
    A[CCTV / Frontend] -->|Video Frames| B(Backend Server)
    B <-->|WebSocket Stream (Live)| C{PetroVision PPE Engine}
    C -->|Frame Processing| D[PyTorch / YOLO Model]
    D -->|Bounding Boxes & Alerts| C
    C -->|Processed Stream| B
