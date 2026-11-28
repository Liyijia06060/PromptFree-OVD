# -*- coding: utf-8 -*-
"""
align_open_words_to_lvis.py  (NEW)

Post-hoc align open-vocabulary predictions (open_words.json/jsonl) to LVIS category_id,
and export LVIS det-format JSON:
  [{"image_id": int, "category_id": int, "bbox": [x,y,w,h], "score": float}, ...]

Mapping modes:
  M0: exact only
  M1: exact + LVIS synonyms (if provided in GT) + small manual alias dict
  M2: M1 + OpenCLIP text nearest-neighbor, with optional sim threshold drop

Notes:
- "Unified protocol" is achieved by using the same mapping procedure (M0/M1/M2 + thresholds)
  across datasets, while the *target label set* is taken from each dataset's GT categories.
- This script is LVIS-specialized mainly because LVIS GT often provides per-category "synonyms".
"""

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


# ---------------- I/O ----------------
def _safe_write_json(obj: Any, out_path: str) -> None:
    out_path = str(out_path)
    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        shutil.move(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass


def _load_json_or_jsonl(path: str) -> Any:
    """
    Accept:
      - JSON list/dict
      - JSONL: one json object per line (returns list)
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    s = raw.lstrip()
    if not s:
        return None
    if s[0] in "[{":
        return json.loads(raw)
    # jsonl
    out = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out


# ---------------- text normalization ----------------
def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = s.replace("_", " ").replace("-", " ")
    for ch in ["'", '"', "’", "“", "”", "(", ")", "[", "]", "{", "}", ",", ";", ":", "."]:
        s = s.replace(ch, " ")
    while "  " in s:
        s = s.replace("  ", " ")
    return s.strip()


def _collect_lvis_name_maps(gt: Dict[str, Any]) -> Tuple[List[str], List[int], Dict[str, int], Dict[str, int]]:
    cats = gt.get("categories", [])
    if not isinstance(cats, list) or not cats:
        raise RuntimeError("GT json has no categories[]")

    canon_names = [str(c.get("name", "")).strip() for c in cats]
    cat_ids = [int(c["id"]) for c in cats]
    canon_norm = [_norm(n) for n in canon_names]

    id_by_canon: Dict[str, int] = {n: cid for n, cid in zip(canon_norm, cat_ids) if n}

    # LVIS often provides "synonyms": [...]
    id_by_all: Dict[str, int] = dict(id_by_canon)
    for c in cats:
        cid = int(c["id"])
        syns = c.get("synonyms", None)
        if isinstance(syns, (list, tuple)):
            for s in syns:
                sn = _norm(str(s))
                if sn and (sn not in id_by_all):
                    id_by_all[sn] = cid

    return canon_norm, cat_ids, id_by_canon, id_by_all


# ---------------- OpenCLIP encoder (for M2) ----------------
class _OpenCLIPTextEncoder:
    def __init__(self, arch: str, ckpt: str, device: str = "cuda:0", prompt_ens: int = 1):
        import torch
        import open_clip

        self.torch = torch
        dev = device
        if dev.startswith("cuda") and not torch.cuda.is_available():
            dev = "cpu"
        self.device = dev

        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=ckpt)
        self.model = model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(arch)

        self.templates = (
            ["{}", "a photo of a {}", "a close-up photo of a {}", "a small {}", "a large {}"]
            if int(prompt_ens) == 1
            else ["{}"]
        )

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Returns L2-normalized features: (N, D), float32 numpy.
        Applies prompt-ensemble averaging if templates>1.
        """
        torch = self.torch
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        # expand texts for prompt ensemble
        all_text: List[str] = []
        seg = [0]
        for t in texts:
            for tp in self.templates:
                all_text.append(tp.format(t))
            seg.append(len(all_text))

        with torch.inference_mode():
            toks = self.tokenizer(all_text).to(self.device)
            feats = self.model.encode_text(toks)
            feats = feats / feats.norm(dim=-1, keepdim=True)

            out = []
            for i in range(len(texts)):
                s, e = seg[i], seg[i + 1]
                v = feats[s:e].mean(dim=0)
                v = v / v.norm(dim=-1, keepdim=True)
                out.append(v)
            out = torch.stack(out, dim=0)

        return out.float().cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="GT LVIS instances json")
    ap.add_argument("--pred_open", required=True, help="open_words predictions json/jsonl")
    ap.add_argument("--pred_aligned", required=True, help="output aligned LVIS det json")
    ap.add_argument("--align_stats", default="", help="output align stats json (optional)")
    ap.add_argument("--map_mode", default="M2", choices=["M0", "M1", "M2"], help="mapping mode")
    ap.add_argument("--clip_arch", default="ViT-L-14-336")
    ap.add_argument("--clip_ckpt", default="openai")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--prompt_ens", type=int, default=1)
    ap.add_argument("--sim_thr", type=float, default=0.28, help="(M2) drop semantic mapping if best cosine sim < sim_thr; set 0 to disable")
    ap.add_argument("--sanity_min_overlap", type=float, default=0.90, help="min overlap ratio between pred image_ids and GT image_ids")
    ap.add_argument("--keep_unmapped", type=int, default=0, help="if 1, keep unmapped labels with category_id=-1 (NOT recommended for LVIS API)")
    ap.add_argument("--debug_topk", type=int, default=0)
    args = ap.parse_args()

    gt = _load_json_or_jsonl(args.gt)
    preds = _load_json_or_jsonl(args.pred_open)
    if not isinstance(gt, dict):
        raise RuntimeError("GT is not a JSON dict.")
    if not isinstance(preds, list) or not preds:
        raise RuntimeError("pred_open is empty or not a list/JSONL.")

    # --- sanity: image_id overlap ---
    gt_ids = {int(im["id"]) for im in gt.get("images", []) if isinstance(im, dict) and "id" in im}
    pred_ids = {int(p["image_id"]) for p in preds if isinstance(p, dict) and "image_id" in p}
    inter = len(gt_ids & pred_ids)
    overlap = inter / max(1, len(pred_ids))
    if overlap < float(args.sanity_min_overlap):
        raise RuntimeError(
            f"[SANITY FAIL] image_id overlap too low: {overlap:.3f} (inter={inter}, pred_imgs={len(pred_ids)}, gt_imgs={len(gt_ids)}). "
            f"Check the GT json used during inference."
        )

    lvis_norm_names, lvis_ids, id_by_canon, id_by_all = _collect_lvis_name_maps(gt)
    lookup = id_by_canon if args.map_mode == "M0" else id_by_all

    # labels from open_words
    def _pick_label(p: Dict[str, Any]) -> str:
        # prefer 'label'; allow fallback keys
        for k in ["label", "open_label", "open_name", "text", "class_name"]:
            if k in p and p.get(k) is not None:
                return str(p.get(k))
        return ""

    labels_norm = [_norm(_pick_label(p)) for p in preds if isinstance(p, dict)]
    uniq = sorted(set([x for x in labels_norm if x]))

    # manual aliases: map abbreviations/variants -> canonical-ish form
    alias = {
        "cellphone": "cell phone",
        "mobile phone": "cell phone",
        "smartphone": "cell phone",
        "tv": "television",
        "sofa": "couch",
        "bike": "bicycle",
        "motorbike": "motorcycle",
        "aeroplane": "airplane",
        "hair dryer": "hair drier",
        "diningtable": "dining table",
    }

    mapped: Dict[str, int] = {}
    need: List[str] = []

    for lab in uniq:
        lab2 = lab
        if args.map_mode in ("M1", "M2"):
            lab2 = alias.get(lab, lab)
        if lab2 in lookup:
            mapped[lab] = int(lookup[lab2])
        else:
            need.append(lab)

    low_sim: List[Tuple[str, str, float]] = []
    if args.map_mode == "M2" and need:
        try:
            enc = _OpenCLIPTextEncoder(args.clip_arch, args.clip_ckpt, device=args.device, prompt_ens=int(args.prompt_ens))
        except Exception as e:
            raise RuntimeError(f"[M2] failed to init open_clip: {e}\nInstall: pip install open_clip_torch")

        lvis_emb = enc.encode(lvis_norm_names)  # (Nc, D)
        lab_emb = enc.encode(need)              # (Nl, D)

        sim = lab_emb @ lvis_emb.T
        best = sim.argmax(axis=1)
        best_sim = sim.max(axis=1)

        for i, lab in enumerate(need):
            j = int(best[i])
            s = float(best_sim[i])
            best_name = lvis_norm_names[j]
            best_cid = int(lvis_ids[j])
            if float(args.sim_thr) > 0 and s < float(args.sim_thr):
                low_sim.append((lab, best_name, s))
            else:
                mapped[lab] = best_cid

    low_sim_set = {x[0] for x in low_sim}

    aligned: List[Dict[str, Any]] = []
    drop_unmapped = 0
    drop_low_sim = 0
    unmapped_labels = Counter()
    total_in = 0

    for p in preds:
        if not isinstance(p, dict):
            continue
        total_in += 1

        iid = p.get("image_id", None)
        bb = p.get("bbox", None)
        sc = p.get("score", None)
        if iid is None or sc is None or not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue

        lab = _norm(_pick_label(p))
        if not lab:
            drop_unmapped += 1
            continue

        if lab in low_sim_set:
            drop_low_sim += 1
            unmapped_labels[lab] += 1
            if int(args.keep_unmapped) == 0:
                continue

        cid = mapped.get(lab, None)
        if cid is None:
            drop_unmapped += 1
            unmapped_labels[lab] += 1
            if int(args.keep_unmapped) == 0:
                continue
            cid = -1

        x, y, w, h = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
        if w <= 0 or h <= 0:
            continue

        aligned.append({
            "image_id": int(iid),
            "category_id": int(cid),
            "bbox": [x, y, w, h],
            "score": float(sc),
        })

    _safe_write_json(aligned, args.pred_aligned)

    stats = {
        "tool": "align_open_words_to_lvis.py",
        "map_mode": args.map_mode,
        "gt": os.path.abspath(args.gt),
        "pred_open": os.path.abspath(args.pred_open),
        "pred_aligned": os.path.abspath(args.pred_aligned),
        "n_in": int(total_in),
        "n_out": int(len(aligned)),
        "n_uniq_labels": int(len(uniq)),
        "n_mapped_labels": int(len(mapped)),
        "drop_unmapped": int(drop_unmapped),
        "drop_low_sim": int(drop_low_sim),
        "sim_thr": float(args.sim_thr),
        "clip_arch": args.clip_arch,
        "clip_ckpt": args.clip_ckpt,
        "device": args.device,
        "prompt_ens": int(args.prompt_ens),
        "keep_unmapped": int(args.keep_unmapped),
        "low_sim_samples": [
            {"label": a, "best": b, "sim": float(s)}
            for (a, b, s) in sorted(low_sim, key=lambda z: z[2])[:50]
        ],
        "top_unmapped_labels": [{"label": k, "count": int(v)} for k, v in unmapped_labels.most_common(50)],
    }

    if args.align_stats:
        _safe_write_json(stats, args.align_stats)

    print(f"[OK] wrote aligned preds: {args.pred_aligned}")
    if args.align_stats:
        print(f"[OK] wrote align stats: {args.align_stats}")

    if int(args.debug_topk) > 0:
        print("\n[DEBUG] mapped label examples:")
        for k in list(mapped.keys())[: int(args.debug_topk)]:
            print(f"  {k} -> {mapped[k]}")


if __name__ == "__main__":
    main()
