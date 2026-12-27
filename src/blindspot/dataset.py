"""Evaluate a labeled image collection without training or downloading a dataset."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .cases import environment, read_image
from .model import Classifier
from .perturb import Perturbation, apply, sweep_grid


@dataclass(frozen=True)
class Example:
    name: str
    path: Path
    label: str


def read_manifest(path: Path) -> list[Example]:
    """Read image,label CSV; relative image paths are relative to the manifest."""
    examples = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"image", "label"} <= set(reader.fieldnames or []):
            raise ValueError("Manifest must have image and label columns.")
        for line, row in enumerate(reader, 2):
            name, label = (row.get("image") or "").strip(), (row.get("label") or "").strip()
            if not name or not label:
                raise ValueError(f"Missing image or label on line {line}.")
            image = (path.parent / name).resolve()
            if image in seen:
                raise ValueError(f"Duplicate image on line {line}: {name}")
            if not image.is_file():
                raise ValueError(f"Image not found on line {line}: {name}")
            seen.add(image)
            examples.append(Example(name, image, label))
    if not examples:
        raise ValueError("Manifest contains no images.")
    return examples


def _score(rows: list[dict]) -> dict:
    total = len(rows)
    clean_correct = sum(row["clean_correct"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    new_failures = sum(row["clean_correct"] and not row["correct"] for row in rows)
    return {
        "tests": total,
        "correct": correct,
        "accuracy": correct / total if total else None,
        "clean_correct_tests": clean_correct,
        "new_failures": new_failures,
        "failure_rate_on_clean_correct": new_failures / clean_correct if clean_correct else None,
        "recoveries": sum(not row["clean_correct"] and row["correct"] for row in rows),
    }


def evaluate_dataset(
    examples: Sequence[Example], classifier: Classifier,
    grid: Sequence[Perturbation] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    grid = list(sweep_grid() if grid is None else grid)
    if not examples or not grid:
        raise ValueError("At least one image and perturbation are required.")
    labels = [classifier.resolve_label(example.label) for example in examples]
    clean_rows = []
    rows = []
    for number, (example, label) in enumerate(zip(examples, labels), 1):
        image = read_image(example.path)
        clean = classifier.predict([image], k=1)[0][0]
        clean_correct = clean.label == label
        clean_rows.append({
            "image": example.name, "label": label, "prediction": clean.label,
            "probability": clean.prob, "correct": clean_correct,
        })
        # Bounded batches avoid holding the entire sweep of full-resolution photos.
        for start in range(0, len(grid), 8):
            batch = grid[start:start + 8]
            predictions = classifier.predict([apply(image, p) for p in batch], k=1)
            for p, top in zip(batch, predictions):
                predicted = top[0]
                rows.append({
                    "image": example.name, "label": label, "clean_prediction": clean.label,
                    "clean_correct": clean_correct, "setting": p.describe(), "family": p.family,
                    "prediction": predicted.label, "probability": predicted.prob,
                    "correct": predicted.label == label, "perturbation": p.to_dict(),
                })
        if progress is not None:
            progress(number, len(examples))
    families = sorted({row["family"] for row in rows})
    settings = list(dict.fromkeys(row["setting"] for row in rows))
    return {
        "model": classifier.identity,
        "environment": environment(),
        "images": len(examples), "settings_per_image": len(grid),
        "clean_accuracy": sum(row["correct"] for row in clean_rows) / len(clean_rows),
        "overall": _score(rows),
        "families": {f: _score([row for row in rows if row["family"] == f]) for f in families},
        "settings": {s: _score([row for row in rows if row["setting"] == s]) for s in settings},
        "clean": clean_rows, "predictions": rows,
    }


def summarize(report: dict) -> str:
    lines = [f'{report["images"]} images × {report["settings_per_image"]} settings',
             f'Clean accuracy: {report["clean_accuracy"]:.1%}',
             f'Perturbed accuracy: {report["overall"]["accuracy"]:.1%}',
             "Family           Accuracy    New failure rate*"]
    for family, score in report["families"].items():
        rate = score["failure_rate_on_clean_correct"]
        display = f"{rate:.1%}" if rate is not None else "n/a"
        lines.append(f'{family:<16} {score["accuracy"]:>8.1%}    {display:>12}')
    lines.append("* Among tests of images classified correctly before perturbation.")
    return "\n".join(lines)



def predictions_csv(report: dict, *, failures_only: bool = False) -> str:
    """Export one row per perturbed prediction, with spreadsheet-safe text cells."""
    output = io.StringIO(newline="")
    fields = ["image", "label", "clean_prediction", "clean_correct", "setting", "family",
              "prediction", "probability", "correct"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in report["predictions"]:
        if failures_only and row["correct"]:
            continue
        record = {field: row[field] for field in fields}
        for field, value in record.items():
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                record[field] = "'" + value
        writer.writerow(record)
    return output.getvalue()
