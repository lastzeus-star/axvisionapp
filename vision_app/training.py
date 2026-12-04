from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from vision_app.paths import ARTIFACTS_DIR, DATASET_DIR, DEPLOYMENT_DIR, LABELS_PATH, PROJECT_ROOT
from vision_app.preprocessing import extract_features, feature_spec

RANDOM_STATE = 2026
SPLIT_NAMES = ("test", "validation", "train")
LABEL_NAMES = {"0": "normal", "1": "defect"}


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        expected = {"image_path", "mask_path", "label", "part_group"}
        if set(reader.fieldnames or ()) != expected:
            raise ValueError(f"Manifest columns must be exactly {sorted(expected)}.")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest is empty.")
    for row in rows:
        if row["label"] not in LABEL_NAMES:
            raise ValueError(f"Invalid label {row['label']!r} in {row['image_path']}.")
        if not row["part_group"].startswith("kos"):
            raise ValueError(f"Invalid part group in {row['image_path']}.")
    return rows


def make_group_split(labels: np.ndarray, groups: np.ndarray, random_state: int = RANDOM_STATE) -> dict[str, np.ndarray]:
    if len(labels) != len(groups) or len(labels) == 0:
        raise ValueError("Labels and groups must be non-empty arrays of equal length.")
    if len(np.unique(groups)) < 6:
        raise ValueError("At least six distinct part groups are required for grouped splitting.")

    splitter = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=random_state)
    folds = [test_indices for _, test_indices in splitter.split(np.zeros(len(labels)), labels, groups)]
    split = {
        "test": np.sort(folds[0]),
        "validation": np.sort(folds[1]),
        "train": np.sort(np.concatenate(folds[2:])),
    }
    group_sets = {name: set(groups[indices]) for name, indices in split.items()}
    if group_sets["train"] & group_sets["validation"] or group_sets["train"] & group_sets["test"] or group_sets["validation"] & group_sets["test"]:
        raise RuntimeError("Part group leakage detected between splits.")
    all_indices = np.sort(np.concatenate(list(split.values())))
    if not np.array_equal(all_indices, np.arange(len(labels))):
        raise RuntimeError("Split does not contain every manifest row exactly once.")
    for name, indices in split.items():
        if set(labels[indices]) != {0, 1}:
            raise ValueError(f"The {name} split must contain both classes.")
    return split


def select_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, float]]:
    if len(labels) != len(scores) or len(labels) == 0:
        raise ValueError("Validation labels and scores must be non-empty and aligned.")
    candidates = np.unique(scores)
    candidates = np.append(candidates, np.nextafter(candidates[-1], np.inf))
    best: tuple[float, float, float] | None = None
    best_threshold = float(candidates[0])

    for threshold in candidates:
        predictions = (scores >= threshold).astype(np.int64)
        f1 = float(f1_score(labels, predictions, pos_label=1, zero_division=0))
        recall = float(recall_score(labels, predictions, pos_label=1, zero_division=0))
        key = (f1, recall, -abs(float(threshold)))
        if best is None or key > best:
            best = key
            best_threshold = float(threshold)

    if best is None:
        raise RuntimeError("Could not select a validation threshold.")
    predictions = (scores >= best_threshold).astype(np.int64)
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "defect_precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "defect_recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "defect_f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
    }
    return best_threshold, metrics


def _partition_summary(rows: list[dict[str, str]], indices: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    selected = [rows[int(index)] for index in indices]
    class_counts = Counter(row["label"] for row in selected)
    return {
        "row_count": len(selected),
        "group_count": len(set(groups[indices])),
        "groups": sorted(set(groups[indices])),
        "class_counts": {
            "0_normal": class_counts.get("0", 0),
            "1_defect": class_counts.get("1", 0),
        },
        "image_paths": [row["image_path"] for row in selected],
    }


def _write_json(path: Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train(
    labels_path: Path = LABELS_PATH,
    project_root: Path = PROJECT_ROOT,
    artifacts_dir: Path = ARTIFACTS_DIR,
    deployment_dir: Path = DEPLOYMENT_DIR,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    rows = read_manifest(labels_path)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    groups = np.asarray([row["part_group"] for row in rows], dtype=str)
    split = make_group_split(labels, groups, random_state)

    features = np.vstack([
        extract_features(project_root / row["image_path"])
        for row in rows
    ]).astype(np.float32)

    train_indices = split["train"]
    validation_indices = split["validation"]
    test_indices = split["test"]
    scaler = StandardScaler()
    train_features = scaler.fit_transform(features[train_indices])
    validation_features = scaler.transform(features[validation_indices])
    test_features = scaler.transform(features[test_indices])

    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=3000,
        random_state=random_state,
    )
    classifier.fit(train_features, labels[train_indices])

    validation_scores = classifier.decision_function(validation_features)
    threshold, validation_metrics = select_f1_threshold(labels[validation_indices], validation_scores)
    test_scores = classifier.decision_function(test_features)
    test_predictions = (test_scores >= threshold).astype(np.int64)

    matrix = confusion_matrix(labels[test_indices], test_predictions, labels=[0, 1])
    test_metrics = {
        "accuracy": float(accuracy_score(labels[test_indices], test_predictions)),
        "defect_precision": float(precision_score(labels[test_indices], test_predictions, pos_label=1, zero_division=0)),
        "defect_recall": float(recall_score(labels[test_indices], test_predictions, pos_label=1, zero_division=0)),
        "defect_f1": float(f1_score(labels[test_indices], test_predictions, pos_label=1, zero_division=0)),
        "confusion_matrix": {
            "label_order": ["normal (0)", "defect (1)"],
            "rows_actual_columns_predicted": matrix.tolist(),
        },
        "sample_count": int(len(test_indices)),
    }

    split_content = {
        "random_state": random_state,
        "strategy": "StratifiedGroupKFold(n_splits=6); fold 0=test, fold 1=validation, folds 2-5=train",
        "group_overlap": {
            "train_validation": sorted(set(groups[split["train"]]) & set(groups[split["validation"]])),
            "train_test": sorted(set(groups[split["train"]]) & set(groups[split["test"]])),
            "validation_test": sorted(set(groups[split["validation"]]) & set(groups[split["test"]])),
        },
        "splits": {
            name: _partition_summary(rows, indices, groups)
            for name, indices in split.items()
        },
    }
    if any(split_content["group_overlap"].values()):
        raise RuntimeError("Part group overlap check failed.")

    wrong_rows: list[dict[str, Any]] = []
    for index, prediction, score in zip(test_indices, test_predictions, test_scores, strict=True):
        actual = int(labels[index])
        if int(prediction) != actual:
            row = rows[int(index)]
            wrong_rows.append({
                "image_path": row["image_path"],
                "mask_path": row["mask_path"],
                "part_group": row["part_group"],
                "actual_label": actual,
                "predicted_label": int(prediction),
                "decision_score": float(score),
                "threshold": threshold,
            })

    spec = feature_spec()
    deployment_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "classifier": classifier,
        "scaler": scaler,
        "threshold": threshold,
        "feature_spec": spec,
        "random_state": random_state,
        "score_semantics": "Uncalibrated LogisticRegression decision_function value; not accuracy or probability.",
    }
    joblib.dump(bundle, deployment_dir / "model.joblib")
    _write_json(deployment_dir / "feature_spec.json", spec)

    sample_dir = deployment_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    sorted_test_indices = sorted(test_indices, key=lambda index: rows[int(index)]["image_path"].casefold())
    for label in (0, 1):
        selected = [index for index in sorted_test_indices if labels[index] == label][:3]
        for order, index in enumerate(selected, start=1):
            row = rows[int(index)]
            sample_id = f"{LABEL_NAMES[str(label)]}-{order:02d}"
            filename = f"{sample_id}.jpg"
            shutil.copyfile(project_root / row["image_path"], sample_dir / filename)
            samples.append({
                "id": sample_id,
                "image_url": f"/api/samples/{sample_id}/image",
                "label": label,
                "order": order,
                "filename": filename,
            })
    _write_json(deployment_dir / "samples.json", samples)

    metrics = {
        "label_order": {"0": "normal", "1": "defect"},
        "decision_threshold": threshold,
        "threshold_selection": "Validation-only maximum defect F1; ties prefer higher defect recall.",
        "validation_metrics_at_selected_threshold": validation_metrics,
        "test_metrics_at_selected_threshold": test_metrics,
        "score_semantics": bundle["score_semantics"],
        "wrong_test_case_count": len(wrong_rows),
        "versions": {
            "python": __import__("sys").version.split()[0],
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    _write_json(artifacts_dir / "splits.json", split_content)
    _write_json(artifacts_dir / "evaluation.json", metrics)
    _write_csv(
        artifacts_dir / "misclassified_test.csv",
        ["image_path", "mask_path", "part_group", "actual_label", "predicted_label", "decision_score", "threshold"],
        wrong_rows,
    )
    return {
        "split_content": split_content,
        "metrics": metrics,
        "wrong_rows": wrong_rows,
        "feature_count": features.shape[1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the KolektorSDD CPU classifier.")
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--deployment", type=Path, default=DEPLOYMENT_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    result = train(args.labels, args.project_root, args.artifacts, args.deployment, args.seed)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"Feature count: {result['feature_count']}")
    print(f"Model: {args.deployment / 'model.joblib'}")
    print(f"Misclassified test rows: {len(result['wrong_rows'])}")


if __name__ == "__main__":
    main()
