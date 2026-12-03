import csv
import os
import pickle
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from detector import FaceDetector
from recognizer import FaceRecognizer


BASE_DIR = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DATASET_DIR = BASE_DIR / "dataset"
ORIGINAL_IMAGES_DIR = DATASET_DIR / "Original Images"
FACES_DIR = DATASET_DIR / "Faces"
CSV_PATH = DATASET_DIR / "Dataset.csv"
EMBEDDINGS_PATH = BASE_DIR / "embeddings" / "embeddings.pkl"


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def read_csv_labels(csv_path: Path) -> dict[str, str]:
    if not csv_path.is_file():
        return {}

    labels = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if not {"id", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{csv_path} must contain 'id' and 'label' columns.")

        for row in reader:
            image_id = (row.get("id") or "").strip()
            label = (row.get("label") or "").strip()
            if not image_id or not label:
                continue
            previous_label = labels.setdefault(image_id, label)
            if previous_label != label:
                raise ValueError(f"Conflicting labels for dataset image {image_id}.")
    return labels


def identity_from_path(path: Path, source_root: Path, csv_labels: dict[str, str]) -> str:
    if path.name in csv_labels:
        return csv_labels[path.name]

    relative_parts = path.relative_to(source_root).parts[:-1]
    for part in reversed(relative_parts):
        if part.casefold() not in {"original images", "faces"}:
            return part

    stem_parts = path.stem.rsplit("_", 1)
    if len(stem_parts) == 2 and stem_parts[1].isdigit():
        return stem_parts[0]
    raise ValueError(f"Could not determine an identity label for {path}.")


def normalized_embedding(
    image_path: Path,
    detector: FaceDetector,
    recognizer: FaceRecognizer,
) -> tuple[Optional[np.ndarray], Optional[str]]:
    image = cv2.imread(str(image_path))
    if image is None:
        return None, "image could not be read"

    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side > 1200:
        scale = 1200 / longest_side
        image = cv2.resize(image, (int(width * scale), int(height * scale)))

    try:
        faces = detector.detect(image)
        if faces is None or len(faces) == 0:
            return None, "YuNet found no face"

        face = faces[np.argmax(faces[:, -1])]
        aligned_face = recognizer.align_face(image, face)
        embedding = np.asarray(recognizer.get_embedding(aligned_face), dtype=np.float32)
    except cv2.error as error:
        return None, f"OpenCV extraction failed: {error}"

    embedding = embedding.reshape(-1)
    if embedding.size != 128 or not np.isfinite(embedding).all():
        return None, f"expected a finite 128-D embedding, received {embedding.shape}"

    magnitude = float(np.linalg.norm(embedding))
    if magnitude <= np.finfo(np.float32).eps:
        return None, "SFace returned a zero-length embedding"

    return (embedding / magnitude).reshape(1, 128), None


def fallback_for(
    image_path: Path,
    identity: str,
    fallback_files: dict[str, list[Path]],
    csv_labels: dict[str, str],
    fallback_root: Path,
) -> Path | None:
    for candidate in fallback_files.get(image_path.name, []):
        candidate_identity = identity_from_path(candidate, fallback_root, csv_labels)
        if candidate_identity == identity:
            return candidate
    return None


def load_existing_database() -> dict[str, list[np.ndarray]]:
    if not EMBEDDINGS_PATH.is_file():
        return {}
    with EMBEDDINGS_PATH.open("rb") as embeddings_file:
        database = pickle.load(embeddings_file)
    if not isinstance(database, dict):
        raise ValueError(f"{EMBEDDINGS_PATH} does not contain an embedding database.")
    return database


def merge_existing_registered_embeddings(
    database: dict[str, list[np.ndarray]],
    existing_database: dict[str, list[np.ndarray]],
    registered_identities: set[str],
) -> int:
    preserved = 0
    for identity in registered_identities:
        saved_embeddings = existing_database.get(identity, [])
        if not isinstance(saved_embeddings, (list, tuple)):
            raise ValueError(f"Saved embeddings for {identity} are not a list.")

        current_embeddings = database.setdefault(identity, [])
        normalized_current = [
            np.asarray(embedding, dtype=np.float32).reshape(-1)
            for embedding in current_embeddings
        ]
        for saved_embedding in saved_embeddings:
            vector = np.asarray(saved_embedding, dtype=np.float32).reshape(-1)
            if vector.size != 128 or not np.isfinite(vector).all():
                raise ValueError(f"Saved embedding for {identity} is not a finite 128-D vector.")
            magnitude = float(np.linalg.norm(vector))
            if magnitude <= np.finfo(np.float32).eps:
                raise ValueError(f"Saved embedding for {identity} has zero magnitude.")
            vector = vector / magnitude
            if any(float(np.dot(vector, current)) >= 0.9999 for current in normalized_current):
                continue
            current_embeddings.append(vector.reshape(1, 128))
            normalized_current.append(vector)
            preserved += 1
    return preserved


def save_database(database: dict[str, list[np.ndarray]]) -> None:
    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=EMBEDDINGS_PATH.parent, suffix=".tmp", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            pickle.dump(database, temporary_file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary_path, EMBEDDINGS_PATH)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def generate_embeddings() -> dict[str, list[np.ndarray]]:
    detector = FaceDetector(str(BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"))
    recognizer = FaceRecognizer(str(BASE_DIR / "models" / "face_recognition_sface_2021dec.onnx"))

    database: dict[str, list[np.ndarray]] = {}
    existing_database = load_existing_database()
    source_counts: dict[str, int] = {}
    skipped: list[str] = []
    csv_labels = read_csv_labels(CSV_PATH)

    registered_files = image_files(BASE_DIR / "images")
    registered_identities = {
        identity_from_path(image_path, BASE_DIR / "images", {})
        for image_path in registered_files
    }
    for image_path in registered_files:
        identity = identity_from_path(image_path, BASE_DIR / "images", {})
        embedding, reason = normalized_embedding(image_path, detector, recognizer)
        if embedding is None:
            skipped.append(f"{image_path}: {reason}")
            continue
        database.setdefault(identity, []).append(embedding)
        source_counts["images"] = source_counts.get("images", 0) + 1

    original_files = image_files(ORIGINAL_IMAGES_DIR)
    fallback_files = image_files(FACES_DIR)
    fallback_index: dict[str, list[Path]] = {}
    for image_path in fallback_files:
        fallback_index.setdefault(image_path.name, []).append(image_path)

    if original_files:
        primary_files = original_files
        primary_root = ORIGINAL_IMAGES_DIR
        primary_source = "Original Images"
    else:
        primary_files = fallback_files
        primary_root = FACES_DIR
        primary_source = "Faces"

    for index, image_path in enumerate(primary_files, start=1):
        identity = identity_from_path(image_path, primary_root, csv_labels)
        embedding, reason = normalized_embedding(image_path, detector, recognizer)
        used_fallback = False

        if embedding is None and primary_source == "Original Images":
            fallback_path = fallback_for(
                image_path, identity, fallback_index, csv_labels, FACES_DIR
            )
            if fallback_path is not None:
                embedding, fallback_reason = normalized_embedding(
                    fallback_path, detector, recognizer
                )
                used_fallback = embedding is not None
                if embedding is None:
                    reason = f"{reason}; Faces fallback failed: {fallback_reason}"
            else:
                reason = f"{reason}; no matching Faces fallback"

        if embedding is None:
            skipped.append(f"{image_path}: {reason}")
            continue

        database.setdefault(identity, []).append(embedding)
        source = "Faces fallback" if used_fallback else primary_source
        source_counts[source] = source_counts.get(source, 0) + 1

        if index % 250 == 0:
            print(f"Processed {index}/{len(primary_files)} dataset images...")

    if not database:
        raise RuntimeError("No face embeddings were generated; existing database was not changed.")

    preserved_count = merge_existing_registered_embeddings(
        database, existing_database, registered_identities
    )
    if preserved_count:
        source_counts["preserved existing"] = preserved_count
    save_database(database)

    print(f"\nSaved {sum(map(len, database.values()))} embeddings to {EMBEDDINGS_PATH}")
    print("Source totals: " + ", ".join(f"{key}={value}" for key, value in source_counts.items()))
    print(f"Registered identities: {len(database)}")
    for identity, embeddings in sorted(database.items()):
        print(f"  {identity}: {len(embeddings)}")
    if skipped:
        print(f"Images skipped after detection/fallback: {len(skipped)}")
        for failure in skipped[:20]:
            print(f"  {failure}")
        if len(skipped) > 20:
            print(f"  ... and {len(skipped) - 20} more")

    return database


if __name__ == "__main__":
    generate_embeddings()
