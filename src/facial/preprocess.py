"""Facial image preprocessing for FER."""

from __future__ import annotations

import cv2
import numpy as np

from src.utils import FER_EMOTIONS, FER_IMG_SIZE


def detect_face_bgr(frame: np.ndarray) -> np.ndarray | None:
    """Detect largest face in BGR frame and return grayscale crop."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face = gray[y : y + h, x : x + w]
    return cv2.resize(face, (FER_IMG_SIZE, FER_IMG_SIZE))


def preprocess_face(face_gray: np.ndarray) -> np.ndarray:
    """Normalize face to model input shape (48, 48, 1)."""
    if face_gray.ndim == 3:
        face_gray = cv2.cvtColor(face_gray, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(face_gray, (FER_IMG_SIZE, FER_IMG_SIZE))
    face = face.astype(np.float32) / 255.0
    return face.reshape(FER_IMG_SIZE, FER_IMG_SIZE, 1)


def augment_image(image: np.ndarray) -> np.ndarray:
    """Simple augmentation for training."""
    if np.random.rand() > 0.5:
        image = np.fliplr(image)
    if np.random.rand() > 0.5:
        factor = np.random.uniform(0.8, 1.2)
        image = np.clip(image * factor, 0, 1)
    return image


def emotion_index_to_label(index: int) -> str:
    return FER_EMOTIONS[int(index)]
