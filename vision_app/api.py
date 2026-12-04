from __future__ import annotations

import json
import math
import re
from io import BytesIO
from pathlib import Path
from typing import Annotated, Literal

import joblib
from docx import Document
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from vision_app.paths import DEPLOYMENT_DIR, PROJECT_ROOT
from vision_app.preprocessing import explain_contributions, extract_features

MAX_IMAGE_BYTES = 4 * 1024 * 1024
WEB_DIR = PROJECT_ROOT / "web"


class ReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product_name: str = Field(default="", max_length=120)
    note: str = Field(default="", max_length=500)
    draft: str = Field(min_length=1, max_length=8000)
    prediction: Literal[0, 1]
    decision_score: float
    threshold: float
    source: Literal["practice", "gemini"]
    reviewed: bool

    @field_validator("decision_score", "threshold")
    @classmethod
    def require_finite_number(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Score and threshold must be finite numbers.")
        return value


def load_bundle(model_path: Path) -> dict[str, object] | None:
    if not model_path.is_file():
        return None
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or not {"classifier", "scaler", "threshold", "feature_spec"} <= bundle.keys():
        raise ValueError(f"Invalid model bundle: {model_path}")
    return bundle


def load_samples(samples_path: Path) -> list[dict[str, object]]:
    if not samples_path.is_file():
        return []
    data = json.loads(samples_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Invalid sample manifest: {samples_path}")
    samples: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for sample in data:
        if not isinstance(sample, dict):
            raise ValueError(f"Invalid sample entry in {samples_path}")
        sample_id = sample.get("id")
        filename = sample.get("filename")
        label = sample.get("label")
        order = sample.get("order")
        if (
            not isinstance(sample_id, str)
            or re.fullmatch(r"(normal|defect)-\d{2}", sample_id) is None
            or sample_id in seen_ids
            or not isinstance(filename, str)
            or filename != f"{sample_id}.jpg"
            or label not in (0, 1)
            or not isinstance(order, int)
        ):
            raise ValueError(f"Invalid sample entry in {samples_path}")
        seen_ids.add(sample_id)
        samples.append({
            "id": sample_id,
            "filename": filename,
            "label": label,
            "order": order,
            "image_url": f"/api/samples/{sample_id}/image",
        })
    return sorted(samples, key=lambda sample: (int(sample["label"]), int(sample["order"])))


def build_report_document(request: ReportRequest) -> bytes:
    if not request.reviewed:
        raise HTTPException(status_code=400, detail="초안을 직접 검토하고 확인한 뒤 다운로드할 수 있습니다.")

    document = Document()
    document.add_heading("금속 표면 검사 보고서", 0)
    document.add_paragraph("교육용 KolektorSDD 모델 결과이며 임의 제품의 품질을 보증하지 않습니다.")
    document.add_heading("검사 결과", level=1)
    document.add_paragraph(f"제품명: {request.product_name or '미기재'}")
    document.add_paragraph(f"판정: {'불량' if request.prediction == 1 else '정상'}")
    document.add_paragraph(f"모델 내부 점수: {request.decision_score:+.6f}")
    document.add_paragraph(f"판정 임계값: {request.threshold:+.6f}")
    document.add_paragraph("점수는 LogisticRegression 원시 decision_function 값이며 정확도나 보정된 불량 확률이 아닙니다.")
    if request.note:
        document.add_paragraph(f"검사 메모: {request.note}")
    document.add_heading("검토한 초안", level=1)
    document.add_paragraph(request.draft)
    document.add_paragraph(
        "불량 설명은 HOG/밝기 특징에 대한 모델의 추정 기여이며, "
        "물리적 결함 원인 분석이나 품질 보증이 아닙니다."
    )
    document.add_paragraph(
        "문안 출처: " + ("Gemini AI 생성 초안(사용자 검토 완료)" if request.source == "gemini" else "로컬 연습 초안(사용자 검토 완료)")
    )

    output = BytesIO()
    document.save(output)
    return output.getvalue()


def create_app(
    model_bundle: dict[str, object] | None = None,
    deployment_dir: Path = DEPLOYMENT_DIR,
) -> FastAPI:
    app = FastAPI(title="KolektorSDD 교육용 검사 앱")
    app.state.model_bundle = model_bundle if model_bundle is not None else load_bundle(deployment_dir / "model.joblib")
    app.state.samples = load_samples(deployment_dir / "samples.json")
    app.state.sample_dir = deployment_dir / "samples"

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ready" if app.state.model_bundle is not None else "model_missing",
            "model_loaded": app.state.model_bundle is not None,
        }

    @app.post("/api/predict")
    async def predict(file: Annotated[UploadFile, File()]) -> dict[str, object]:
        if app.state.model_bundle is None:
            raise HTTPException(status_code=503, detail="학습 모델을 찾을 수 없습니다. 먼저 학습을 실행하세요.")
        filename = Path(file.filename or "").name
        extension = Path(filename).suffix.lower()
        if filename.lower().endswith("_label.bmp"):
            raise HTTPException(status_code=415, detail="정답 마스크(_label.bmp)는 검사 사진으로 사용할 수 없습니다.")
        if extension not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            raise HTTPException(status_code=415, detail="JPG, PNG, WebP, BMP 사진만 검사할 수 있습니다.")
        if file.content_type not in {
            "image/jpeg",
            "image/png",
            "image/webp",
            "image/bmp",
            "image/x-bmp",
            "image/x-ms-bmp",
            "application/octet-stream",
        }:
            raise HTTPException(status_code=415, detail="JPG, PNG, WebP, BMP 사진만 검사할 수 있습니다.")

        content = await file.read(MAX_IMAGE_BYTES + 1)
        await file.close()
        if not content:
            raise HTTPException(status_code=400, detail="빈 파일입니다.")
        if len(content) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="사진 크기는 4 MiB 이하여야 합니다.")
        try:
            features = extract_features(content)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        bundle = app.state.model_bundle
        scaler = bundle["scaler"]
        classifier = bundle["classifier"]
        scaled_features = scaler.transform(features.reshape(1, -1))
        decision_score = float(classifier.decision_function(scaled_features)[0])
        threshold = float(bundle["threshold"])
        prediction = int(decision_score >= threshold)
        hog_feature_count = int(bundle["feature_spec"]["hog"]["feature_count"])
        reason = explain_contributions(features, scaler, classifier, hog_feature_count, prediction == 1)
        return {
            "prediction": prediction,
            "decision_score": decision_score,
            "threshold": threshold,
            "score_semantics": "uncalibrated decision_function; not accuracy or probability",
            "reason": reason,
        }

    @app.get("/api/samples")
    def get_samples() -> dict[str, list[dict[str, object]]]:
        if not app.state.samples:
            raise HTTPException(status_code=503, detail="배포용 시험 샘플을 찾을 수 없습니다.")
        return {"samples": app.state.samples}

    @app.get("/api/samples/{sample_id}/image")
    def get_sample_image(sample_id: str) -> FileResponse:
        sample = next((entry for entry in app.state.samples if entry["id"] == sample_id), None)
        if sample is None:
            raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.")
        image_path = app.state.sample_dir / str(sample["filename"])
        if not image_path.is_file():
            raise HTTPException(status_code=404, detail="시험 샘플 JPG 파일을 찾을 수 없습니다.")
        return FileResponse(
            image_path,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.post("/api/report/docx")
    def download_report(request: ReportRequest) -> StreamingResponse:
        content = build_report_document(request)
        return StreamingResponse(
            BytesIO(content),
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": 'attachment; filename="inspection-report.docx"'},
        )

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
