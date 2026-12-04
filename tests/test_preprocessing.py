from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vision_app.preprocessing import extract_features, feature_spec


def test_feature_extraction_is_same_for_jpeg_path_and_bytes(tmp_path: Path) -> None:
    image_path = tmp_path / "surface.jpg"
    Image.new("RGB", (90, 40), (120, 80, 60)).save(image_path, format="JPEG")

    from_path = extract_features(image_path)
    from_bytes = extract_features(image_path.read_bytes())

    assert from_path.shape == (feature_spec()["feature_count"],)
    assert np.array_equal(from_path, from_bytes)


@pytest.mark.parametrize(
    ("image_format", "extension"),
    [("PNG", ".png"), ("WEBP", ".webp"), ("BMP", ".bmp")],
)
def test_common_raster_formats_are_supported(tmp_path: Path, image_format: str, extension: str) -> None:
    image_path = tmp_path / f"surface{extension}"
    Image.new("RGB", (20, 20), (50, 100, 150)).save(image_path, format=image_format)

    features = extract_features(image_path)

    assert features.shape == (feature_spec()["feature_count"],)


def test_unsupported_image_format_is_rejected(tmp_path: Path) -> None:
    png_path = tmp_path / "not-really-jpg.jpg"
    Image.new("RGB", (20, 20)).save(png_path, format="GIF")

    with pytest.raises(ValueError, match="formats are supported"):
        extract_features(png_path)
