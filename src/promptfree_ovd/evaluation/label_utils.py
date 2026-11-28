"""Legacy label normalization and mapping templates."""

import re
import numpy as np
from typing import List, Dict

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
            s = s[len(a) :]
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


def _encode_text_batch(model, tokenizer, texts: List[str], templates: List[str], device: str) -> np.ndarray:
    """
    Encode texts with prompt ensembling. Returns (N, D) float32 numpy, L2-normalized.
    """
    import torch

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
