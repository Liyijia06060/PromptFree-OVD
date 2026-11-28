# -*- coding: utf-8 -*-
"""
align_open_words_to_coco80.py

Post-hoc label mapping: open-vocabulary labels -> COCO category_id (COCO det-format).

Input (--pred_open): JSON list OR JSONL.
Each pred must have:
  - image_id: int
  - bbox: [x,y,w,h]
  - score: float
  - label: str

Output (--pred_aligned): COCO det json list:
  [{"image_id","category_id","bbox","score", ...extra fields...}, ...]

Output (--align_stats): mapping stats json

Mapping order:
  M0: exact only
  M1: exact + alias + fuzzy(close match)
  M2: M1 + CLIP text-NN (optional sim threshold drop)

Notes:
- Designed to be compatible with your updated yuan10 outputs:
  clip_p1, score_geo, margin_open_logit, neg_margin_logit, coco80_id, coco80_name,
  coco80_pmax, gate_score80, gate_pass80, gate_pass_open, gate_pass_neg, size, etc.
- Also compatible with older fields: p1, s80, margin80, margin_open, neg_score, etc.
"""

import os
import re
import json
import argparse
from collections import Counter
from typing import Dict, List, Tuple, Any, Iterable, Optional

import numpy as np

try:
    import torch
    import open_clip
except Exception:
    torch = None
    open_clip = None


_RE_PUNCT = re.compile(r"[^a-z0-9\s]+")


def normalize_label(s: str) -> str:
    """Normalize to improve exact/alias/fuzzy matching."""
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = s.replace("_", " ").replace("-", " ")
    s = _RE_PUNCT.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for a in ("a ", "an ", "the "):
        if s.startswith(a):
            s = s[len(a):]
    # simple plural trim
    if len(s) > 4 and s.endswith("s") and not s.endswith(("ss", "us", "is")):
        s = s[:-1]
    return s


def build_coco80_aliases(coco_names: List[str]) -> Dict[str, str]:
    """
    alias_norm -> canonical_name (as in coco_names).
    We store canonical as the original COCO category string to map back to id.
    """
    canon = {normalize_label(n): n for n in coco_names}
    alias: Dict[str, str] = {}

    def add(a: str, canonical: str) -> None:
        a_n = normalize_label(a)
        c_n = normalize_label(canonical)
        if a_n and c_n in canon:
            alias[a_n] = canon[c_n]

    add("aeroplane", "airplane")
    add("plane", "airplane")
    add("aircraft", "airplane")

    add("auto", "car")
    add("automobile", "car")

    add("bike", "bicycle")

    add("motorbike", "motorcycle")

    add("cellphone", "cell phone")
    add("mobile phone", "cell phone")
    add("smartphone", "cell phone")

    add("television", "tv")
    add("monitor", "tv")

    add("sofa", "couch")

    add("diningtable", "dining table")
    add("table", "dining table")  # optional: aggressive; keep if you want

    add("trafficlight", "traffic light")
    add("stoplight", "traffic light")

    add("firehydrant", "fire hydrant")

    add("pottedplant", "potted plant")
    add("house plant", "potted plant")
    add("plant", "potted plant")  # optional: aggressive; keep if you want

    add("hairdryer", "hair drier")
    add("hair dryer", "hair drier")

    add("fridge", "refrigerator")

    add("teddy", "teddy bear")
    add("stuffed animal", "teddy bear")
    add("plush toy", "teddy bear")

    add("toilet seat", "toilet")
    add("toilet bowl", "toilet")

    # plural auto
    for n in coco_names:
        nn = normalize_label(n)
        if nn and not nn.endswith("s"):
            alias[nn + "s"] = n

    return alias


def stream_json_or_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    """Yield dicts from a JSON list file or a JSONL file."""
    with open(path, "r", encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            data = json.load(f)
            if isinstance(data, list):
                for x in data:
                    if isinstance(x, dict):
                        yield x
            return
        # jsonl
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                x = json.loads(line)
                if isinstance(x, dict):
                    yield x
            except Exception:
                continue


class JsonListWriter:
    """Stream write a JSON list without holding all entries in RAM."""
    def __init__(self, path: str) -> None:
        self.path = path
        self.f = open(path, "w", encoding="utf-8", newline="\n")
        self.first = True
        self.f.write("[\n")

    def write(self, obj: Dict[str, Any]) -> None:
        if not self.first:
            self.f.write(",\n")
        self.first = False
        self.f.write(json.dumps(obj, ensure_ascii=False))

    def close(self) -> None:
        self.f.write("\n]\n")
        self.f.close()


def _require_clip() -> None:
    if torch is None or open_clip is None:
        raise RuntimeError("M2 mapping requires torch + open_clip_torch.")


def _encode_text_batch(model, tokenizer, texts: List[str], templates: List[str], device: str) -> np.ndarray:
    """
    Encode texts with prompt ensembling. Returns (N, D) float32 numpy, L2-normalized.
    """
    with torch.no_grad():
        embs = []
        for t in templates:
            prompts = [t.format(x) for x in texts]
            tok = tokenizer(prompts).to(device)
            te = model.encode_text(tok)
            te = te / te.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            embs.append(te)
        te = torch.stack(embs, dim=0).mean(dim=0)
        te = te / te.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return te.detach().cpu().float().numpy()


def load_coco_categories(gt_path: str) -> Tuple[List[int], List[str], Dict[int, str], Dict[str, int]]:
    gt = json.load(open(gt_path, "r", encoding="utf-8"))
    cats = gt.get("categories", [])
    if not cats:
        raise ValueError(f"[gt] No 'categories' in: {gt_path}")
    cat_ids = [int(c["id"]) for c in cats]
    cat_names = [str(c["name"]) for c in cats]
    id2name = {int(c["id"]): str(c["name"]) for c in cats}
    norm2id = {normalize_label(str(c["name"])): int(c["id"]) for c in cats}
    return cat_ids, cat_names, id2name, norm2id


def _safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _safe_int(x, default=-1) -> int:
    try:
        return int(x)
    except Exception:
        return int(default)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred_open", required=True)
    ap.add_argument("--pred_aligned", required=True)
    ap.add_argument("--align_stats", required=True)

    ap.add_argument("--map_mode", default="M2", choices=["M0", "M1", "M2"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--clip_model", default="ViT-L-14-336")
    ap.add_argument("--clip_pretrained", default="openai")
    ap.add_argument("--clip_batch", type=int, default=256)
    ap.add_argument("--clip_sim_thr", type=float, default=-1.0,
                    help="if >0, drop CLIP-mapped labels with best_sim < thr (M2 only)")
    ap.add_argument("--topk_unmapped", type=int, default=50)
    ap.add_argument("--keep_extra_fields", type=int, default=1)

    # if your labels are super noisy, you can set this to 0 to disable fuzzy in M1/M2
    ap.add_argument("--fuzzy_enable", type=int, default=1)
    ap.add_argument("--fuzzy_cutoff", type=float, default=0.92)

    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.pred_aligned)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.align_stats)), exist_ok=True)

    cat_ids, cat_names, id2name, norm2id = load_coco_categories(args.gt)
    coco_norm_names = [normalize_label(n) for n in cat_names]
    alias = build_coco80_aliases(cat_names)

    # Pass 1: collect unique labels (normalized) + remember a representative raw label
    label_counter = Counter()
    rep_raw: Dict[str, str] = {}
    for p in stream_json_or_jsonl(args.pred_open):
        raw = str(p.get("label", "") or "").strip()
        ln = normalize_label(raw) or "<EMPTY>"
        label_counter[ln] += 1
        if ln not in rep_raw and raw:
            rep_raw[ln] = raw

    label2cid: Dict[str, Optional[int]] = {}
    label2src: Dict[str, str] = {}
    label2clip_sim: Dict[str, float] = {}

    import difflib

    for ln in label_counter.keys():
        if ln == "<EMPTY>":
            label2cid[ln] = None
            label2src[ln] = "empty"
            continue

        if ln in norm2id:
            label2cid[ln] = norm2id[ln]
            label2src[ln] = "exact"
            continue

        if ln in alias:
            canon_name = alias[ln]
            cid = norm2id.get(normalize_label(canon_name), None)
            label2cid[ln] = cid
            label2src[ln] = "alias" if cid is not None else "alias_miss"
            continue

        if args.map_mode in ("M1", "M2") and int(args.fuzzy_enable) == 1:
            close = difflib.get_close_matches(ln, coco_norm_names, n=1, cutoff=float(args.fuzzy_cutoff))
            if close:
                label2cid[ln] = norm2id[close[0]]
                label2src[ln] = "fuzzy"
                continue

        label2cid[ln] = None
        label2src[ln] = "unmapped"

    # Pass 2: CLIP mapping (M2)
    if args.map_mode == "M2":
        _require_clip()
        templates = ["{}", "a photo of a {}", "a photo of the {}", "a {}"]
        device = args.device

        model, _, _ = open_clip.create_model_and_transforms(
            args.clip_model, pretrained=args.clip_pretrained, device=device
        )
        tokenizer = open_clip.get_tokenizer(args.clip_model)
        model.eval()

        # encode COCO category names (use original names, not normalized)
        cat_emb_parts = []
        for i in range(0, len(cat_names), int(args.clip_batch)):
            chunk = cat_names[i:i + int(args.clip_batch)]
            cat_emb_parts.append(_encode_text_batch(model, tokenizer, chunk, templates, device))
        cat_emb = np.concatenate(cat_emb_parts, axis=0)

        # need list in normalized-space but encode with representative RAW text when possible
        need_norm = [ln for ln, cid in label2cid.items() if cid is None and ln not in ("<EMPTY>",)]
        need_text = [rep_raw.get(ln, ln) for ln in need_norm]  # encode raw is usually better

        for i in range(0, len(need_norm), int(args.clip_batch)):
            chunk_norm = need_norm[i:i + int(args.clip_batch)]
            chunk_txt = need_text[i:i + int(args.clip_batch)]

            em = _encode_text_batch(model, tokenizer, chunk_txt, templates, device)
            sims = em @ cat_emb.T
            best = sims.argmax(axis=1)
            best_sim = sims.max(axis=1)

            for ln, j, s in zip(chunk_norm, best.tolist(), best_sim.tolist()):
                s = float(s)
                label2clip_sim[ln] = s
                if args.clip_sim_thr > 0 and s < float(args.clip_sim_thr):
                    # keep unmapped
                    continue
                label2cid[ln] = int(cat_ids[int(j)])  # COCO real id
                label2src[ln] = "clip"

    # Pass 3: stream write aligned preds
    writer = JsonListWriter(args.pred_aligned)

    total = kept = dropped = 0
    by_src = Counter()
    unmapped = Counter()

    # This list is tuned for your updated yuan10, plus older compatibility.
    # We also coerce some key fields to float/int to avoid numpy/torch scalar JSON issues.
    extra_keys = [
        # always useful debug
        "label",
        "size",

        # old / common
        "objectness",
        "p1",
        "s80",
        "margin80",
        "margin_open",
        "neg_score",
        "neg_delta",
        "open_top1",
        "open_top2",
        "open_top1_score",
        "open_top2_score",

        # new yuan10 fields
        "clip_p1",
        "score_geo",
        "score",
        "open_top1_logit",
        "open_top2_logit",
        "margin_open_logit",
        "neg_max_logit",
        "neg_margin_logit",
        "coco80_id",
        "coco80_name",
        "coco80_pmax",
        "coco80_margin",
        "gate_score80",
        "gate_pass80",
        "gate_pass_open",
        "gate_pass_neg",
    ]

    float_keys = {
        "score", "objectness", "p1", "clip_p1", "s80", "margin80", "margin_open",
        "open_top1_score", "open_top2_score", "score_geo",
        "open_top1_logit", "open_top2_logit", "margin_open_logit",
        "neg_score", "neg_delta", "neg_max_logit", "neg_margin_logit",
        "coco80_pmax", "coco80_margin", "gate_score80",
    }
    int_keys = {"yolo_cls", "open_top1", "open_top2", "coco80_id", "gate_pass80", "gate_pass_open", "gate_pass_neg"}

    for p in stream_json_or_jsonl(args.pred_open):
        total += 1
        raw_label = str(p.get("label", "") or "").strip()
        ln = normalize_label(raw_label) or "<EMPTY>"
        cid = label2cid.get(ln, None)
        src = label2src.get(ln, "unmapped")

        if cid is None:
            dropped += 1
            unmapped[ln] += 1
            continue

        kept += 1
        by_src[src] += 1

        out = {
            "image_id": _safe_int(p.get("image_id", -1), -1),
            "category_id": int(cid),
            "bbox": [float(x) for x in p["bbox"]],
            "score": _safe_float(p.get("score", 0.0), 0.0),
        }

        if int(args.keep_extra_fields) == 1:
            for k in extra_keys:
                if k not in p:
                    continue
                v = p[k]
                if k in float_keys:
                    out[k] = _safe_float(v, 0.0)
                elif k in int_keys:
                    out[k] = _safe_int(v, -1)
                else:
                    # strings / misc dicts
                    out[k] = v

            # If you want to record mapping provenance per prediction:
            out["align_src"] = src
            if ln in label2clip_sim:
                out["align_clip_sim"] = _safe_float(label2clip_sim.get(ln, 0.0), 0.0)

        writer.write(out)

    writer.close()

    clip_sims = list(label2clip_sim.values())
    stats = {
        "gt": os.path.abspath(args.gt),
        "pred_open": os.path.abspath(args.pred_open),
        "pred_aligned": os.path.abspath(args.pred_aligned),
        "map_mode": args.map_mode,
        "clip_model": args.clip_model,
        "clip_pretrained": args.clip_pretrained,
        "clip_sim_thr": float(args.clip_sim_thr),
        "total_pred": int(total),
        "kept_pred": int(kept),
        "dropped_pred": int(dropped),
        "drop_rate": (float(dropped) / float(total)) if total else 0.0,
        "by_source": dict(by_src),
        "n_unique_labels": int(len(label_counter)),
        "n_unique_unmapped": int(sum(1 for k, cid in label2cid.items() if cid is None and k != "<EMPTY>")),
        "top_unmapped": [{"label": k, "count": int(v)} for k, v in unmapped.most_common(int(args.topk_unmapped))],
    }
    if clip_sims:
        stats["clip_sim_mean"] = float(np.mean(clip_sims))
        stats["clip_sim_p10"] = float(np.quantile(clip_sims, 0.10))
        stats["clip_sim_p50"] = float(np.quantile(clip_sims, 0.50))
        stats["clip_sim_p90"] = float(np.quantile(clip_sims, 0.90))

    with open(args.align_stats, "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"[OK] aligned: kept={kept}/{total} drop_rate={stats['drop_rate']:.4f}")
    print(f"[OK] wrote: {args.pred_aligned}")
    print(f"[OK] wrote: {args.align_stats}")


if __name__ == "__main__":
    main()
