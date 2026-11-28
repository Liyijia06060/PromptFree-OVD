"""Composable single-image inference. No annotations or category mapping required."""

from __future__ import annotations
import time
import numpy as np
from .config import InferenceConfig


class DetectionPipeline:
    def __init__(self, config: dict):
        import cv2, torch
        from .models.yolo_proposals import load_yolo
        from .models.clip_encoder import load_clip
        from .models.text_embeddings import build_text_embeds, build_text_embeds_aliases
        from .gating.coco_prototypes import COCO80_NAMES, COCO80_ALIASES
        from .gating.negative_prototypes import _parse_neg_words
        from .features.preprocessing import _MEAN, _STD, infer_clip_size
        from .retrieval.lexical_index import LexicalIndex

        self.config = config
        self.args = InferenceConfig(**config["inference"])
        a = self.args
        a.validate()
        cv2.setNumThreads(a.opencv_threads)
        self.device = torch.device(a.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use --set inference.device=cpu")
        torch.backends.cudnn.benchmark = config["runtime"]["cudnn_benchmark"]
        torch.use_deterministic_algorithms(config["runtime"]["deterministic"])
        torch.manual_seed(config["runtime"]["seed"])
        np.random.seed(config["runtime"]["seed"])
        self.fp16 = self.device.type == "cuda" and a.fp16 == 1
        self.dtype = torch.float16 if self.fp16 else torch.float32
        self.yolo = load_yolo(config["paths"]["weights"][config["backbone"]], config["paths"]["ultralytics_root"])
        self.closed = config["task"] == "closed"
        names = self.yolo.names
        names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
        self.yolo_names = names
        self.yolo2co80 = torch.tensor(
            [COCO80_NAMES.index(n) if n in COCO80_NAMES else -1 for n in names], device=self.device, dtype=torch.long
        )
        if self.closed:
            return
        self.model = load_clip(a.clip_arch, config["paths"]["clip_checkpoint"], self.device, self.fp16)
        self.mean = _MEAN.to(self.device, dtype=self.dtype)
        self.std = _STD.to(self.device, dtype=self.dtype)
        self.size = infer_clip_size(a.clip_arch)
        self.lexicon = LexicalIndex(
            config["paths"]["lexicons"][config["lexicon"]],
            self.device,
            self.dtype,
            bool(a.faiss_use_gpu),
            bool(a.faiss_enable),
        )
        if a.coco80_syn:
            self.t80 = build_text_embeds_aliases(
                self.model, a.clip_arch, COCO80_NAMES, COCO80_ALIASES, self.device, a.prompt_ens, self.dtype
            )
        else:
            self.t80 = build_text_embeds(self.model, a.clip_arch, COCO80_NAMES, self.device, a.prompt_ens, self.dtype)
        self.tneg = (
            build_text_embeds(
                self.model, a.clip_arch, _parse_neg_words(a.neg_words), self.device, a.prompt_ens, self.dtype
            )
            if a.neg_enable
            else None
        )

    def predict(self, image, image_id: int = 0) -> tuple[list[dict], dict]:
        import cv2, torch
        from .models.yolo_proposals import get_proposals
        from .retrieval.image_candidates import select_candidates
        from .features.roi_encoder import encode_regions
        from .retrieval.region_naming import match_regions
        from .gating.hallucination_gate import apply_gate
        from .postprocess.scoring import write_detections
        from .gating.coco_prototypes import COCO80_IDS

        a = self.args
        dev = self.device
        bgr = cv2.imread(str(image), cv2.IMREAD_COLOR) if not isinstance(image, np.ndarray) else image
        if bgr is None or bgr.size == 0:
            raise ValueError(f"Cannot decode image: {image}")

        def sync():
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

        sync()
        start = time.perf_counter()
        with torch.inference_mode():
            boxes, obj, classes = get_proposals(
                bgr,
                self.yolo,
                dev.index if dev.type == "cuda" else "cpu",
                a.score_thr,
                a.nms_iou,
                a.max_boxes,
                a.min_box_wh,
            )
            count = len(boxes)
            if self.closed:
                rows = []
                for box, score, cls in zip(boxes, obj, classes):
                    co = int(self.yolo2co80[int(cls)])
                    if co < 0:
                        raise ValueError("Closed-set category cannot be mapped to COCO80")
                    x, y, x2, y2 = map(float, box)
                    rows.append(
                        {
                            "image_id": image_id,
                            "category_id": COCO80_IDS[co],
                            "label": self.yolo_names[int(cls)],
                            "bbox": [x, y, x2 - x, y2 - y],
                            "score": float(score),
                            "objectness": float(score),
                        }
                    )
                sync()
                return rows, {"raw_proposals": count, "detections": len(rows), "seconds": time.perf_counter() - start}
            if a.obj_thr > 0:
                k = np.nonzero(obj >= a.obj_thr)[0]
                boxes, obj, classes = boxes[k], obj[k], classes[k]
            if len(boxes) == 0:
                return [], {"raw_proposals": count, "detections": 0, "seconds": time.perf_counter() - start}
            if a.pre_roi_score_thr > 0 or a.pre_roi_topk > 0:
                mask = np.ones(len(boxes), dtype=bool)
                if a.pre_roi_score_thr > 0:
                    mask &= obj >= a.pre_roi_score_thr
                k = np.nonzero(mask)[0]
                if a.pre_roi_topk > 0 and len(k) > a.pre_roi_topk:
                    k = k[np.argsort(obj[k])[::-1][: a.pre_roi_topk]]
                # Legacy quirk: empty prefilter keeps original proposals. Deliberately preserved.
                if 0 < len(k) < len(boxes):
                    boxes, obj, classes = boxes[k], obj[k], classes[k]
            if a.shrink > 0:
                sh = a.shrink
                boxes = np.array(
                    [
                        [x1 + sh * (x2 - x1), y1 + sh * (y2 - y1), x2 - sh * (x2 - x1), y2 - sh * (y2 - y1)]
                        for x1, y1, x2, y2 in boxes
                    ],
                    np.float32,
                )
            sync()
            after_yolo = time.perf_counter()
            idx, timg, prior, boost = select_candidates(
                bgr,
                boxes,
                self.model,
                self.lexicon.embeddings,
                self.lexicon.index,
                a,
                dev,
                self.dtype,
                self.mean,
                self.std,
                self.size,
                max(a.t, 1e-6),
                self.fp16,
            )
            sync()
            after_global = time.perf_counter()
            regions, tiny = encode_regions(
                bgr, boxes, self.model, a, dev, self.dtype, self.mean, self.std, self.size, self.fp16
            )
            sync()
            after_regions = time.perf_counter()
            evidence = match_regions(regions, timg, self.t80, self.tneg, prior, boost, a, max(a.t, 1e-6), self.fp16)
            h, w = bgr.shape[:2]
            keep, obj_tensor, s80 = apply_gate(evidence, boxes, obj, classes, self.yolo2co80, a, dev, regions, w, h)
            rows = write_detections(evidence, keep, obj_tensor, s80, boxes, idx, self.lexicon.vocab, image_id, a)
        sync()
        end = time.perf_counter()
        return rows, {
            "raw_proposals": count,
            "roi_encoded": len(boxes),
            "tiny_encoded": tiny,
            "gate_kept": int(keep.sum()),
            "detections": len(rows),
            "seconds": end - start,
            "timing": {
                "yolo": after_yolo - start,
                "global": after_global - after_yolo,
                "roi": after_regions - after_global,
                "scoring_gate": end - after_regions,
            },
            "faiss_gpu": self.lexicon.gpu,
        }
