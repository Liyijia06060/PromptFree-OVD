"""Frozen detector adapter and original proposal filtering."""

import numpy as np
import torch


def get_proposals(img_bgr, yolo, device_idx=None, conf_thr=0.001, iou_nms=0.70, max_boxes=300, min_wh=0):
    pred = yolo.predict(
        img_bgr,
        conf=conf_thr,
        iou=iou_nms,
        max_det=int(max_boxes),
        verbose=False,
        device=device_idx if device_idx is not None else None,
    )[0]
    if pred.boxes is None or pred.boxes.xyxy.numel() == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)

    boxes = pred.boxes.xyxy.detach().cpu()
    scores = pred.boxes.conf.detach().cpu()
    if hasattr(pred.boxes, "cls") and pred.boxes.cls is not None:
        cls = pred.boxes.cls.detach().cpu().to(torch.long).view(-1)
    else:
        cls = torch.zeros_like(scores, dtype=torch.long)

    if min_wh > 0:
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        k = (w >= min_wh) & (h >= min_wh)
        boxes = boxes[k]
        scores = scores[k]
        cls = cls[k]

    if boxes.shape[0] > max_boxes:
        o = torch.argsort(scores, descending=True)[:max_boxes]
        boxes = boxes[o]
        scores = scores[o]
        cls = cls[o]

    return boxes.numpy().astype(np.float32), scores.numpy().astype(np.float32), cls.numpy().astype(np.int64)


def load_yolo(weights: str, implementation_root: str = ""):
    import sys
    from pathlib import Path

    if implementation_root:
        root = Path(implementation_root).resolve()
        if not (root / "ultralytics").is_dir():
            raise FileNotFoundError(f"No ultralytics package under {root}")
        if "ultralytics" in sys.modules:
            loaded = Path(sys.modules["ultralytics"].__file__).resolve()
            if not loaded.is_relative_to(root):
                raise RuntimeError("Another ultralytics implementation is already imported; start a fresh process")
        sys.path.insert(0, str(root))
    if not Path(weights).is_file():
        raise FileNotFoundError(f"YOLO checkpoint missing: {weights}")
    from ultralytics import YOLO

    # Historical checkpoints contain model classes. Load only trusted official/local files.
    original = torch.load

    def trusted_load(*a, **kw):
        kw.setdefault("weights_only", False)
        return original(*a, **kw)

    torch.load = trusted_load
    try:
        model = YOLO(weights)
    finally:
        torch.load = original
    model.model.eval()
    for p in model.model.parameters():
        p.requires_grad_(False)
    return model


def export_proposals(config: dict, images: str, output: str):
    """Export the detector's raw candidates before open-vocabulary filtering."""
    import os
    import cv2
    from pathlib import Path
    from promptfree_ovd.evaluation.datasets import image_manifest
    from promptfree_ovd.experiments.tracking import file_identity
    from promptfree_ovd.utils.io import write_json

    out = Path(output)
    if out.exists():
        raise FileExistsError(f"Use a fresh proposal output: {out}")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(out.resolve().parent / "library_settings"))
    a = config["inference"]
    device = torch.device(a["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --set inference.device=cpu")
    items = image_manifest(images, limit=config["runtime"]["limit"])
    weights = config["paths"]["weights"][config["backbone"]]
    model = load_yolo(weights, config["paths"]["ultralytics_root"])
    records = []
    for item in items:
        bgr = cv2.imread(item["path"], cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot decode image: {item['path']}")
        with torch.inference_mode():
            boxes, scores, classes = get_proposals(
                bgr,
                model,
                device.index if device.type == "cuda" else "cpu",
                a["score_thr"],
                a["nms_iou"],
                a["max_boxes"],
                a["min_box_wh"],
            )
        for box, score, cls in zip(boxes, scores, classes):
            x, y, x2, y2 = map(float, box)
            records.append(
                {
                    "image_id": item["image_id"],
                    "bbox": [x, y, x2 - x, y2 - y],
                    "objectness": float(score),
                    "detector_class_id": int(cls),
                }
            )
    write_json(
        out,
        {
            "kind": "raw_yolo_proposals",
            "bbox_format": "xywh",
            "images": items,
            "proposals": records,
            "model": file_identity(weights),
            "settings": {k: a[k] for k in ["score_thr", "nms_iou", "max_boxes", "min_box_wh"]},
        },
    )
    return out.resolve()
