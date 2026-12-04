from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, UnidentifiedImageError
from skimage.feature import hog

IMAGE_SIZE = (128, 128)
HOG_ORIENTATIONS = 9
PIXELS_PER_CELL = (16, 16)
CELLS_PER_BLOCK = (2, 2)
BRIGHTNESS_FEATURE_NAMES = (
    "brightness_mean",
    "brightness_std",
    "brightness_p10",
    "brightness_p50",
    "brightness_p90",
)
SUPPORTED_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP"})


def _read_image(source: Path | bytes | bytearray | BinaryIO) -> Image.Image:
    try:
        if isinstance(source, Path):
            image_context = Image.open(source)
        elif isinstance(source, (bytes, bytearray)):
            image_context = Image.open(BytesIO(source))
        else:
            image_context = Image.open(source)
        with image_context as image:
            if image.format not in SUPPORTED_IMAGE_FORMATS:
                supported = ", ".join(sorted(SUPPORTED_IMAGE_FORMATS))
                raise ValueError(f"Only these image formats are supported: {supported}.")
            image.load()
            return image.convert("L")
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError("The uploaded file is not a readable supported image.") from error


def extract_features(source: Path | bytes | bytearray | BinaryIO) -> np.ndarray:
    grayscale = _read_image(source).resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    pixels = np.asarray(grayscale, dtype=np.float32) / 255.0
    hog_features = hog(
        pixels,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    brightness_features = np.asarray(
        [
            pixels.mean(),
            pixels.std(),
            *np.percentile(pixels, [10, 50, 90]),
        ],
        dtype=np.float32,
    )
    return np.concatenate((hog_features.astype(np.float32), brightness_features))


def feature_spec() -> dict[str, object]:
    pixels = np.zeros(IMAGE_SIZE, dtype=np.float32)
    hog_shape = hog(
        pixels,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=False,
    ).shape
    hog_length = int(np.prod(hog_shape))
    return {
        "version": 1,
        "input": "JPEG, PNG, WebP, or BMP; decoded to grayscale before feature extraction",
        "image_size": [IMAGE_SIZE[0], IMAGE_SIZE[1]],
        "grayscale": "Pillow convert('L')",
        "resize": "Pillow BILINEAR",
        "hog": {
            "orientations": HOG_ORIENTATIONS,
            "pixels_per_cell": list(PIXELS_PER_CELL),
            "cells_per_block": list(CELLS_PER_BLOCK),
            "block_norm": "L2-Hys",
            "feature_shape": list(hog_shape),
            "feature_count": hog_length,
        },
        "brightness_features": list(BRIGHTNESS_FEATURE_NAMES),
        "feature_count": hog_length + len(BRIGHTNESS_FEATURE_NAMES),
        "score_semantics": "Uncalibrated LogisticRegression decision_function value; not accuracy or probability.",
    }


def explain_contributions(
    features: np.ndarray,
    scaler: object,
    classifier: object,
    hog_feature_count: int,
    predicted_defect: bool,
) -> str:
    scaled = scaler.transform(features.reshape(1, -1))[0]
    raw_contributions = scaled * classifier.coef_[0]
    contributions = raw_contributions if predicted_defect else -raw_contributions
    hog_positive = float(np.maximum(contributions[:hog_feature_count], 0).sum())
    brightness_positive = float(np.maximum(contributions[hog_feature_count:], 0).sum())

    if max(hog_positive, brightness_positive) <= 1e-8:
        return (
            "HOG 질감·경계와 밝기 통계가 함께 점수에 반영되었습니다. "
            "이 특징 기여는 실제 결함 원인이나 결함 위치를 진단하지 않습니다."
        )
    if hog_positive > brightness_positive:
        leading_feature = "HOG 경계·방향 특징이"
    else:
        leading_feature = "밝기 통계 특징이"
    direction = "불량" if predicted_defect else "정상"
    return (
        f"이 사진에서는 {leading_feature} {direction} 판정 방향 점수에 더 크게 기여했습니다. "
        "이는 학습 특징의 추정 기여이며 실제 결함 원인이나 위치 진단이 아닙니다."
    )
