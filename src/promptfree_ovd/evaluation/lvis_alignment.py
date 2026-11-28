"""LVIS taxonomy projection using official annotation synonyms."""

from __future__ import annotations
from typing import Dict, Any, List, Tuple
import numpy as np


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

        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=ckpt, force_quick_gelu=True)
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


def align_predictions(
    predictions: list[dict], categories: list[dict], config: dict, semantic_encoder=None
) -> tuple[list[dict], dict]:
    names, ids, canonical, all_names = _collect_lvis_name_maps({"categories": categories})
    e = config["evaluation"]
    lookup = canonical if e["map_mode"] == "M0" else all_names
    aliases = {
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
    labels = list(dict.fromkeys(_norm(p["label"]) for p in predictions))
    table = {}
    for label in labels:
        cid = lookup.get(label)
        if cid is None and e["map_mode"] != "M0":
            cid = lookup.get(aliases.get(label, label))
        table[label] = (cid, "exact" if label in canonical else "synonym")
    need = [k for k, v in table.items() if v[0] is None and k]
    sims_by_label = {}
    if e["map_mode"] == "M2" and need:
        if semantic_encoder is None:
            enc = _OpenCLIPTextEncoder(
                config["inference"]["clip_arch"],
                config["paths"]["clip_checkpoint"],
                config["inference"]["device"],
                config["inference"]["prompt_ens"],
            )
            semantic_encoder = enc.encode
        batch = max(1, min(64, e["clip_batch"]))
        cat = np.concatenate([semantic_encoder(names[i : i + batch]) for i in range(0, len(names), batch)])
        for st in range(0, len(need), batch):
            keys = need[st : st + batch]
            sims = semantic_encoder(keys) @ cat.T
            for label, v in zip(keys, sims):
                j = int(v.argmax())
                score = float(v[j])
                sims_by_label[label] = score
                if score >= e["lvis_sim_thr"]:
                    table[label] = (ids[j], "clip")
    result = []
    for p in predictions:
        label = _norm(p["label"])
        cid, src = table[label]
        if cid is not None:
            row = {**p, "category_id": cid, "align_src": src}
            if label in sims_by_label:
                row["align_clip_sim"] = sims_by_label[label]
            result.append(row)
    return result, {
        "map_mode": e["map_mode"],
        "taxonomy": "LVIS",
        "n_in": len(predictions),
        "n_out": len(result),
        "sim_thr": e["lvis_sim_thr"],
        "template_count": 5 if config["inference"]["prompt_ens"] else 1,
    }
