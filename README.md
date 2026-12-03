# FaceVision

**Live Demo:** [https://facevision-sr30.onrender.com](https://facevision-sr30.onrender.com/)

FaceVision is a real-time, CPU-optimized face detection and recognition web application built with **OpenCV** (**YuNet** & **SFace** ONNX models) and **FastAPI**. The backend serves a lightweight single-viewport browser interface for image uploads and live webcam captures, matching detected faces against a 128-D embedding database via cosine similarity.

## Highlights & Features

- **Dual Input Modes**: Drag-and-drop image upload and live browser webcam capture with optional continuous auto-scan
- **YuNet Face Detection**: Fast, lightweight ONNX localization with 5-point facial landmark extraction (eyes, nose tip, mouth corners)
- **SFace Recognition Pipeline**: Geometric face alignment, 128-D feature embedding extraction, and configurable cosine-similarity thresholding to flag unknown individuals
- **Annotated Visual Output**: Real-time rendering of bounding boxes, facial keypoints, predicted identities, similarity scores, and per-frame inference latency (`ms`)
- **REST API & Health Checks**: Clean `POST /api/recognize` JSON endpoint, interactive Swagger docs (`/docs`), and `GET /health` monitoring for cloud deployments
- **Standalone Utilities**: Modular CLI scripts for local OpenCV webcam streaming, embedding database generation, pairwise similarity analysis, and PCA visualization

## Processing Pipeline

```text
Image upload or browser webcam capture
        |
        v
Image decoding to OpenCV BGR
        |
        v
YuNet face detection and five-point landmarks
        |
        v
SFace alignment and 128-D embedding extraction
        |
        v
Cosine similarity matching against embeddings/embeddings.pkl
        |
        v
Annotated JPEG and detection metadata (JSON)
