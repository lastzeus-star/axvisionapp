import argparse
import csv
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from vision_app.paths import DATASET_DIR, LABELS_PATH, PROJECT_ROOT

FIELDNAMES = ("image_path", "mask_path", "label", "part_group")


def build_manifest(dataset_dir: Path, project_root: Path = PROJECT_ROOT) -> list[dict[str, str]]:
    image_paths = sorted(
        (path for path in dataset_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".jpg"),
        key=lambda path: path.as_posix().casefold(),
    )
    mask_paths = {
        path.resolve()
        for path in dataset_dir.rglob("*")
        if path.is_file() and path.name.lower().endswith("_label.bmp")
    }
    image_mask_pairs: list[tuple[Path, Path]] = []
    rows: list[dict[str, str]] = []
    errors: list[str] = []
    counts: Counter[int] = Counter()

    for image_path in image_paths:
        group = image_path.parent.name
        if re.fullmatch(r"kos\d{2}", group) is None:
            errors.append(f"Invalid part group folder: {image_path.parent}")
            continue

        mask_path = image_path.with_name(f"{image_path.stem}_label.bmp")
        if not mask_path.is_file():
            errors.append(f"Missing mask for image: {image_path}")
            continue

        try:
            with Image.open(image_path) as image:
                if image.format != "JPEG":
                    errors.append(f"Image is not JPEG: {image_path}")
                    continue
                image.verify()
            with Image.open(mask_path) as mask:
                if mask.format != "BMP":
                    errors.append(f"Label is not BMP: {mask_path}")
                    continue
                mask_pixels = np.asarray(mask)
                if mask_pixels.size == 0:
                    errors.append(f"Empty mask: {mask_path}")
                    continue
                label = int(np.any(mask_pixels > 0))
        except (OSError, UnidentifiedImageError, ValueError) as error:
            errors.append(f"Cannot read image/mask pair {image_path}: {error}")
            continue

        image_mask_pairs.append((image_path, mask_path))
        counts[label] += 1
        try:
            image_relative = image_path.resolve().relative_to(project_root.resolve()).as_posix()
            mask_relative = mask_path.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            errors.append(f"Dataset must be inside the selected project root: {image_path}")
            continue
        rows.append({
            "image_path": image_relative,
            "mask_path": mask_relative,
            "label": str(label),
            "part_group": group,
        })

    paired_masks = {mask.resolve() for _, mask in image_mask_pairs}
    orphan_masks = sorted(mask_paths - paired_masks, key=str.casefold)
    if orphan_masks:
        errors.extend(f"Mask has no paired JPG: {path}" for path in orphan_masks)

    if errors:
        raise ValueError("Dataset validation failed:\n" + "\n".join(errors))
    if not rows:
        raise ValueError(f"No valid JPG/BMP pairs found in {dataset_dir}")
    if set(counts) != {0, 1}:
        raise ValueError(f"Expected both normal and defective samples; found {dict(counts)}")
    return rows


def write_manifest(rows: list[dict[str, str]], output_path: Path, force: bool = False) -> Counter[int]:
    if output_path.exists() and not force:
        raise FileExistsError(f"{output_path} already exists. Use --force to replace it.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[int] = Counter(int(row["label"]) for row in rows)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=output_path.parent,
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            writer = csv.DictWriter(temp_file, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        temp_path.replace(output_path)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build labels.csv from JPG/BMP pairs.")
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--output", type=Path, default=LABELS_PATH)
    parser.add_argument("--force", action="store_true", help="Replace an existing manifest.")
    args = parser.parse_args()

    rows = build_manifest(args.dataset.resolve())
    counts = write_manifest(rows, args.output.resolve(), args.force)
    print(f"Images and masks verified: {len(rows)}")
    print(f"Normal (0): {counts[0]}")
    print(f"Defective (1): {counts[1]}")
    print(f"Manifest: {args.output.resolve()}")


if __name__ == "__main__":
    main()
