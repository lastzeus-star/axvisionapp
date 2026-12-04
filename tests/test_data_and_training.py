import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vision_app.build_labels import build_manifest, write_manifest
from vision_app.training import make_group_split, select_f1_threshold


def _write_pair(root: Path, group: str, part: str, defective: bool) -> None:
    directory = root / group
    directory.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (20, 12), (80, 90, 100)).save(directory / f"{part}.jpg", format="JPEG")
    mask = Image.new("L", (20, 12), 0)
    if defective:
        mask.putpixel((3, 5), 255)
    mask.save(directory / f"{part}_label.bmp", format="BMP")


def test_manifest_derives_labels_and_rejects_unpaired_files(tmp_path: Path) -> None:
    _write_pair(tmp_path, "kos01", "Part0", defective=False)
    _write_pair(tmp_path, "kos01", "Part1", defective=True)

    rows = build_manifest(tmp_path, project_root=tmp_path.parent)

    assert [row["label"] for row in rows] == ["0", "1"]
    assert all(row["part_group"] == "kos01" for row in rows)
    output = tmp_path / "labels.csv"
    counts = write_manifest(rows, output)
    with output.open(encoding="utf-8-sig", newline="") as file:
        saved = list(csv.DictReader(file))
    assert len(saved) == 2
    assert counts == {0: 1, 1: 1}
    with pytest.raises(FileExistsError):
        write_manifest(rows, output)

    (tmp_path / "kos02").mkdir()
    Image.new("RGB", (10, 10)).save(tmp_path / "kos02" / "orphan.jpg", format="JPEG")
    with pytest.raises(ValueError, match="Missing mask"):
        build_manifest(tmp_path, project_root=tmp_path.parent)


def test_group_splits_are_disjoint_and_cover_each_row() -> None:
    labels = np.tile(np.asarray([1, 0, 0, 0, 0, 0, 0, 0]), 12)
    groups = np.repeat(np.asarray([f"kos{i:02}" for i in range(1, 13)]), 8)

    split = make_group_split(labels, groups, random_state=17)
    group_sets = {name: set(groups[indices]) for name, indices in split.items()}

    assert group_sets["train"].isdisjoint(group_sets["validation"])
    assert group_sets["train"].isdisjoint(group_sets["test"])
    assert group_sets["validation"].isdisjoint(group_sets["test"])
    assert sorted(np.concatenate(list(split.values())).tolist()) == list(range(len(labels)))
    assert all(set(labels[indices]) == {0, 1} for indices in split.values())


def test_validation_threshold_is_selected_from_supplied_scores() -> None:
    labels = np.asarray([0, 0, 1, 1])
    scores = np.asarray([-2.0, -0.5, 0.2, 1.4])

    threshold, metrics = select_f1_threshold(labels, scores)

    assert threshold == pytest.approx(0.2)
    assert metrics["defect_f1"] == 1.0
    assert metrics["defect_recall"] == 1.0
