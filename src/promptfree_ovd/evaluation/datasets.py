"""Deterministic image manifests and annotation subsets; GT never enters prediction."""

from __future__ import annotations
from pathlib import Path
from urllib.parse import urlparse
from promptfree_ovd.utils.io import read_json


def image_manifest(images: str, annotations: str | None = None, limit: int = 0) -> list[dict]:
    root = Path(images)
    if not root.exists():
        raise FileNotFoundError(f"Images missing: {root}")
    paths = (
        [root]
        if root.is_file()
        else sorted(p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    )
    if not paths:
        raise ValueError(f"No images found: {root}")
    mapping = {}
    ids = set()
    if annotations:
        gt = read_json(annotations)
        for image in gt["images"]:
            name = image.get("file_name") or Path(urlparse(image.get("coco_url", "")).path).name
            iid = int(image["id"])
            ids.add(iid)
            for key in (name, Path(name).name):
                if key in mapping and mapping[key] != iid:
                    raise ValueError(f"Ambiguous GT filename: {key}")
                mapping[key] = iid
    result = []
    used = set()
    for n, p in enumerate(paths):
        rel = p.name if root.is_file() else p.relative_to(root).as_posix()
        iid = mapping.get(rel, mapping.get(p.name))
        if iid is None and annotations:
            digits = "".join(c for c in p.stem if c.isdigit())
            if digits and int(digits) in ids:
                iid = int(digits)
            else:
                continue
        if iid is None:
            iid = n
        if iid in used:
            raise ValueError(f"Duplicate image_id {iid} for {p}")
        used.add(iid)
        result.append({"image_id": iid, "path": str(p.resolve()), "file_name": rel})
    if not result:
        raise ValueError("No image files match the supplied annotation IDs")
    return result[:limit] if limit else result


def subset_annotations(gt: dict, image_ids: set[int]) -> dict:
    available = {int(x["id"]) for x in gt["images"]}
    if not image_ids <= available:
        raise ValueError("Prediction manifest contains unknown image IDs")
    return {
        **gt,
        "info": gt.get("info", {}),
        "images": [x for x in gt["images"] if int(x["id"]) in image_ids],
        "annotations": [a for a in gt["annotations"] if int(a["image_id"]) in image_ids],
    }
