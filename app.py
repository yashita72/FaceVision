import base64
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from detector import FaceDetector
from recognizer import FaceRecognizer


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATHS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/"
        "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/"
        "models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}
MIN_MODEL_SIZE = 1_000_000


def ensure_models() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for filename, url in MODEL_PATHS.items():
        model_path = MODEL_DIR / filename
        if model_path.is_file() and model_path.stat().st_size >= MIN_MODEL_SIZE:
            continue

        temporary_path = None
        try:
            with requests.get(url, stream=True, timeout=(10, 90)) as response:
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(
                    mode="wb", dir=MODEL_DIR, suffix=".download", delete=False
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    first_chunk = True
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        if first_chunk and (
                            chunk.startswith(b"version https://git-lfs")
                            or chunk.lstrip().startswith((b"<!DOCTYPE", b"<html"))
                        ):
                            raise RuntimeError(
                                f"Downloaded model {filename} is not a valid model file."
                            )
                        first_chunk = False
                        temporary_file.write(chunk)

            if temporary_path.stat().st_size == 0:
                raise RuntimeError(f"Downloaded model {filename} is empty.")
            temporary_path.replace(model_path)
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not download required model {filename}.") from exc
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


@asynccontextmanager
async def lifespan(application: FastAPI):
    ensure_models()
    application.state.detector = FaceDetector(
        str(MODEL_DIR / "face_detection_yunet_2023mar.onnx")
    )
    application.state.recognizer = FaceRecognizer(
        str(MODEL_DIR / "face_recognition_sface_2021dec.onnx"),
        db_path=str(BASE_DIR / "embeddings" / "embeddings.pkl"),
    )
    yield


app = FastAPI(title="FaceVision", lifespan=lifespan)
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)


@app.get("/")
def home() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/recognize")
def recognize(
    request: Request,
    image: Annotated[UploadFile, File()],
    threshold: Annotated[float, Form()] = 0.65,
) -> dict:
    if not 0.0 <= threshold <= 1.0:
        raise HTTPException(status_code=422, detail="threshold must be between 0 and 1.")

    started_at = time.perf_counter()
    image_bytes = image.file.read()
    frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")

    detector: FaceDetector = request.app.state.detector
    recognizer: FaceRecognizer = request.app.state.recognizer
    annotated = frame.copy()
    detections = []
    faces = detector.detect(frame)

    if faces is not None:
        for face in faces:
            x, y, width, height = face[:4].astype(int)
            landmarks = face[4:14].reshape(5, 2).astype(int)
            aligned_face = recognizer.align_face(frame, face)
            embedding = recognizer.get_embedding(aligned_face)
            name, similarity = recognizer.match(embedding, threshold=threshold)
            confidence = float(face[-1])
            similarity = float(similarity)
            color = (0, 0, 255) if name == "Unknown" else (0, 180, 0)

            cv2.rectangle(
                annotated,
                (x, y),
                (x + width, y + height),
                color,
                2,
            )
            for point in landmarks:
                cv2.circle(annotated, tuple(point), 3, (255, 0, 0), -1)

            label_y = max(25, y - 35)
            cv2.putText(
                annotated,
                name,
                (x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )
            cv2.putText(
                annotated,
                f"{similarity * 100:.1f}%",
                (x, max(45, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )
            detections.append(
                {
                    "name": name,
                    "confidence": confidence,
                    "similarity_score": similarity,
                    "bbox": {
                        "x": int(x),
                        "y": int(y),
                        "width": int(width),
                        "height": int(height),
                    },
                }
            )

    encoded_ok, encoded_image = cv2.imencode(
        ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    if not encoded_ok:
        raise HTTPException(status_code=500, detail="Could not encode the annotated image.")

    return {
        "annotated_image": base64.b64encode(encoded_image).decode("ascii"),
        "detections": detections,
        "inference_time_ms": round((time.perf_counter() - started_at) * 1000, 2),
    }
