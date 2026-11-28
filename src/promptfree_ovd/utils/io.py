"""Atomic outputs and strict structural validation."""

from __future__ import annotations
import json, os, tempfile, math
from pathlib import Path
from typing import Any


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            # Legacy debug margins may be +/-Infinity when all competitors are suppressed.
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_predictions(path: str | Path, aligned: bool = False) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError(f"Empty/truncated predictions file: {path}")
    records = (
        json.loads(text) if text.startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    validate_predictions(records, aligned)
    return records


def validate_predictions(records: list[dict], aligned: bool = False) -> None:
    if not isinstance(records, list):
        raise ValueError("Predictions must be a JSON list or JSONL records")
    for i, r in enumerate(records):
        required = {"image_id", "bbox", "score", "category_id" if aligned else "label"}
        if not isinstance(r, dict) or required - set(r):
            raise ValueError(f"Prediction {i}: missing {required - set(r) if isinstance(r, dict) else required}")
        if not isinstance(r["image_id"], int):
            raise ValueError("image_id must be an integer")
        box = r["bbox"]
        if len(box) != 4 or not all(math.isfinite(float(v)) for v in box) or min(box[2:]) <= 0:
            raise ValueError(f"Invalid bbox at {i}")
        if not math.isfinite(float(r["score"])):
            raise ValueError(f"Nonfinite score at {i}")
