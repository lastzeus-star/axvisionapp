from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "KolektorSDD"
LABELS_PATH = PROJECT_ROOT / "data" / "labels.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEPLOYMENT_DIR = PROJECT_ROOT / "deployment"
