# FaceVision

FaceVision is a face detection and recognition application built with OpenCV YuNet and SFace. The FastAPI backend serves a lightweight browser interface for image uploads and webcam captures, and compares detected faces against the local embedding database.

## Features

- Image upload and drag-and-drop recognition
- Browser webcam capture with optional automatic scanning
- YuNet face detection and five-point facial landmarks
- SFace face alignment, embedding extraction, and cosine-similarity matching
- Annotated images with bounding boxes, landmarks, names, and similarity scores
- JSON recognition API and deployment health endpoint
- Standalone scripts for webcam recognition and embedding utilities

## Processing pipeline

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
SFace alignment and embedding extraction
        |
        v
Cosine similarity matching against embeddings/embeddings.pkl
        |
        v
Annotated JPEG and detection metadata
```

## Project structure

```text
FaceVision/
├── app.py                         # FastAPI API and model lifecycle
├── static/
│   └── index.html                 # Vanilla HTML/CSS/JavaScript web UI
├── detector.py                    # FaceDetector (YuNet)
├── recognizer.py                  # FaceRecognizer (SFace and embedding matching)
├── utils.py                       # Shared utilities
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── embeddings/
│   └── embeddings.pkl             # Known-face embedding database
├── images/                        # Reference images for database generation
├── webcam_demo.py                 # Standalone local webcam demo
├── generate_embeddings.py         # Build the embedding database
├── compare_embeddings.py          # Inspect and compare saved embeddings
├── visualize_embeddings.py        # Visualize embeddings with PCA
├── requirements.txt
└── render.yaml                    # Render free web service configuration
```

## Run locally

Requires Python 3.9 or newer. Install dependencies in a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\Activate.ps1
```

Activate it on Linux or macOS:

```bash
source venv/bin/activate
```

Install dependencies and run the web application:

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), and [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) is the deployment health check.

On startup, the application checks that both ONNX model files are present and at least 1 MB. Missing or smaller files are downloaded from the official OpenCV Zoo GitHub repository before model initialization.

## Recognition API

`POST /api/recognize` accepts `multipart/form-data` with:

- `image`: an image file
- `threshold`: optional cosine similarity threshold from `0` to `1` (default `0.65`)

The JSON response contains `annotated_image` (base64-encoded JPEG), `detections` (name, detector confidence, cosine similarity score, and bounding box), and `inference_time_ms`.

## Standalone scripts

Organize reference images under `images/<person_name>/` and regenerate the embeddings database with:

```bash
python generate_embeddings.py
```

The following tools remain available independently of the web application:

```bash
python webcam_demo.py
python compare_embeddings.py
python visualize_embeddings.py
```
