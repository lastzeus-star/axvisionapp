import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image

from vision_app.api import MAX_IMAGE_BYTES, ReportRequest, build_report_document, create_app
from vision_app.preprocessing import feature_spec


class IdentityScaler:
    def transform(self, values: np.ndarray) -> np.ndarray:
        return values


class ConstantClassifier:
    def __init__(self, score: float = 0.6) -> None:
        self.score = score
        self.coef_ = np.zeros((1, int(feature_spec()["feature_count"])), dtype=np.float32)

    def decision_function(self, values: np.ndarray) -> np.ndarray:
        return np.full(values.shape[0], self.score)


def _jpeg_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (64, 40), (120, 100, 80)).save(output, format="JPEG")
    return output.getvalue()


def _app(tmp_path: Path, model: bool = True):
    deployment = tmp_path / "deployment"
    sample_dir = deployment / "samples"
    sample_dir.mkdir(parents=True)
    sample_path = sample_dir / "normal-01.jpg"
    sample_path.write_bytes(_jpeg_bytes())
    (deployment / "samples.json").write_text(
        json.dumps([{
            "id": "normal-01",
            "filename": "normal-01.jpg",
            "label": 0,
            "order": 1,
        }]),
        encoding="utf-8",
    )
    bundle = None
    if model:
        bundle = {
            "classifier": ConstantClassifier(),
            "scaler": IdentityScaler(),
            "threshold": 0.2,
            "feature_spec": feature_spec(),
        }
    return TestClient(create_app(model_bundle=bundle, deployment_dir=deployment))


def test_prediction_uses_raw_decision_score_and_rejects_mask_bmp(tmp_path: Path) -> None:
    client = _app(tmp_path)

    response = client.post(
        "/api/predict",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] == 1
    assert result["decision_score"] == pytest.approx(0.6)
    assert result["threshold"] == pytest.approx(0.2)
    assert "probability" in result["score_semantics"]
    assert "score" not in result

    bmp = BytesIO()
    Image.new("L", (10, 10), 0).save(bmp, format="BMP")
    mask_response = client.post(
        "/api/predict",
        files={"file": ("sample_label.bmp", bmp.getvalue(), "image/bmp")},
    )
    assert mask_response.status_code == 415


@pytest.mark.parametrize(
    ("image_format", "filename", "content_type"),
    [
        ("PNG", "surface.png", "image/png"),
        ("WEBP", "surface.webp", "image/webp"),
        ("BMP", "surface.bmp", "image/bmp"),
        ("BMP", "surface-x-bmp.bmp", "image/x-bmp"),
    ],
)
def test_prediction_accepts_common_raster_formats(
    tmp_path: Path,
    image_format: str,
    filename: str,
    content_type: str,
) -> None:
    client = _app(tmp_path)
    image = BytesIO()
    Image.new("RGB", (64, 40), (120, 100, 80)).save(image, format=image_format)

    response = client.post(
        "/api/predict",
        files={"file": (filename, image.getvalue(), content_type)},
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == 1


def test_prediction_rejects_label_mask_with_supported_bmp_extension(tmp_path: Path) -> None:
    client = _app(tmp_path)
    mask = BytesIO()
    Image.new("L", (10, 10), 0).save(mask, format="BMP")

    response = client.post(
        "/api/predict",
        files={"file": ("sample_label.bmp", mask.getvalue(), "image/bmp")},
    )

    assert response.status_code == 415
    assert "정답 마스크" in response.json()["detail"]


def test_predict_without_model_returns_explicit_unavailable(tmp_path: Path) -> None:
    client = _app(tmp_path, model=False)
    response = client.post(
        "/api/predict",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 503


def test_prediction_rejects_photos_over_four_mib(tmp_path: Path) -> None:
    client = _app(tmp_path)
    response = client.post(
        "/api/predict",
        files={"file": ("sample.jpg", b"x" * (MAX_IMAGE_BYTES + 1), "image/jpeg")},
    )

    assert response.status_code == 413
    assert "4 MiB" in response.json()["detail"]


def test_samples_serve_only_allowlisted_jpgs(tmp_path: Path) -> None:
    client = _app(tmp_path)
    samples = client.get("/api/samples")
    image = client.get("/api/samples/normal-01/image")
    traversal = client.get("/api/samples/../../secret/image")

    assert samples.status_code == 200
    assert samples.json()["samples"][0]["label"] == 0
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/jpeg"
    assert traversal.status_code in {404, 422}


def test_docx_requires_review_and_does_not_accept_api_key(tmp_path: Path) -> None:
    client = _app(tmp_path)
    payload = {
        "product_name": "sample",
        "note": "",
        "draft": "검토한 문안",
        "prediction": 1,
        "decision_score": 0.6,
        "threshold": 0.2,
        "source": "gemini",
        "reviewed": True,
    }

    document = client.post("/api/report/docx", json=payload)
    parsed = Document(BytesIO(document.content))
    text = "\n".join(paragraph.text for paragraph in parsed.paragraphs)
    assert document.status_code == 200
    assert document.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    assert "검토한 문안" in text
    assert "보정된 불량 확률이 아닙니다" in text

    unreviewed = client.post("/api/report/docx", json={**payload, "reviewed": False})
    assert unreviewed.status_code == 400
    with_key = client.post("/api/report/docx", json={**payload, "gemini_api_key": "must-not-be-accepted"})
    assert with_key.status_code == 422


def test_report_request_has_no_secret_field() -> None:
    with pytest.raises(ValueError):
        ReportRequest.model_validate({
            "draft": "x",
            "prediction": 0,
            "decision_score": 0.0,
            "threshold": 0.0,
            "source": "practice",
            "reviewed": True,
            "gemini_api_key": "not-allowed",
        })


@pytest.mark.parametrize(
    ("field", "value"),
    [("decision_score", "NaN"), ("threshold", "Infinity")],
)
def test_report_rejects_non_finite_scores(tmp_path: Path, field: str, value: str) -> None:
    client = _app(tmp_path)
    payload = {
        "draft": "검토한 문안",
        "prediction": 0,
        "decision_score": 0.1,
        "threshold": 0.0,
        "source": "practice",
        "reviewed": True,
        field: value,
    }

    response = client.post(
        "/api/report/docx",
        content=json.dumps(payload),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
