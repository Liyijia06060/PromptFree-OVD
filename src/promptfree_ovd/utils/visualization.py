"""Render actual stored detections; no synthetic boxes or labels."""

from pathlib import Path
from PIL import Image, ImageDraw
from .io import read_json, read_predictions


def render_predictions(run: str, image_id: int, output: str) -> Path:
    root = Path(run)
    items = read_json(root / "images.json")
    item = next((x for x in items if x["image_id"] == image_id), None)
    if item is None:
        raise ValueError(f"image_id {image_id} is absent from this run's images.json")
    rows = read_predictions(root / "open_words.json")
    with Image.open(item["path"]) as original:
        im = original.convert("RGB")
    draw = ImageDraw.Draw(im)
    for row in rows:
        if row["image_id"] != image_id:
            continue
        x, y, w, h = row["bbox"]
        draw.rectangle([x, y, x + w, y + h], outline="#14b8a6", width=2)
        draw.text((x, max(0, y - 12)), f"{row['label']} {row['score']:.3f}", fill="#f97316")
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return out.resolve()
