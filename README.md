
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

```

## Project Structure

```text
FaceVision/
├── app.py                         # FastAPI server, inference API, and model lifecycle
├── static/
│   └── index.html                 # Single-viewport HTML/CSS/JavaScript web interface
├── detector.py                    # FaceDetector wrapper (YuNet ONNX)
├── recognizer.py                  # FaceRecognizer wrapper (SFace ONNX & cosine matching)
├── utils.py                       # Image decoding and annotation helpers
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── embeddings/
│   └── embeddings.pkl             # Registered-face embedding database
├── images/                        # Reference images for database generation
├── webcam_demo.py                 # Standalone local OpenCV webcam demo
├── generate_embeddings.py         # Build/update the embedding database
├── compare_embeddings.py          # Inspect and compare saved embeddings
├── visualize_embeddings.py        # Visualize 128-D embeddings using PCA
├── requirements.txt
└── render.yaml                    # Render web service deployment configuration

```

## Run Locally

Requires Python 3.9 or newer. Create and activate a virtual environment:

```bash
python -m venv venv

```

* **Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1

```


* **Linux / macOS:**
```bash
source venv/bin/activate

```



Install dependencies and start the FastAPI server:

```bash
pip install -r requirements.txt
uvicorn app:app --reload

```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. Interactive API docs are available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), and [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) provides deployment health status.

> **Note:** On startup, `app.py` verifies that both ONNX model files exist locally and downloads them automatically from the official OpenCV Zoo repository if missing.

## Recognition API

`POST /api/recognize` accepts `multipart/form-data`:

* `image`: Image file (`JPEG`, `PNG`, `WEBP`)
* `threshold`: Optional cosine similarity threshold between `0.0` and `1.0` (default: `0.65`)

Returns JSON containing `annotated_image` (base64-encoded JPEG), `detections` (`name`, `confidence`, `similarity_score`, and `bbox`), and `inference_time_ms`.

## Standalone Scripts

Organize reference images under `images/<person_name>/` and regenerate the embeddings database with:

```bash
python generate_embeddings.py

```

Additional standalone tools:

```bash
python webcam_demo.py
python compare_embeddings.py
python visualize_embeddings.py

```

## Author

**Yashita Gaur**

B.Tech in Artificial Intelligence & Data Science — USAR, GGSIPU

Developed during AI Internship at Bharat Electronics Limited (BEL)

```

