"""Evaluation-only projection with explicit historical and standard semantics."""

from __future__ import annotations
from collections import Counter
import difflib
import numpy as np
from .label_utils import normalize_label, build_coco80_aliases, _encode_text_batch


def standard_normalize(label: str) -> str:
    # Exact matching ignores case and repeated whitespace only; no plural stripping.
    return " ".join(str(label).strip().lower().split())


def lexical_lookup(
    labels: list[str],
    categories: list[dict],
    mode: str = "M2",
    policy: str = "legacy",
    fuzzy_enable: bool = True,
    fuzzy_cutoff: float = 0.92,
) -> dict:
    if mode not in ("M0", "M1", "M2") or policy not in ("legacy", "standard"):
        raise ValueError("Invalid projection mode/policy")
    normalize = normalize_label if policy == "legacy" else standard_normalize
    names = [str(c["name"]) for c in categories]
    exact = {normalize(c["name"]): int(c["id"]) for c in categories}
    aliases = build_coco80_aliases(names)
    table = {}
    for raw in labels:
        key = normalize(raw)
        if not key:
            table[raw] = (None, "empty")
            continue
        if key in exact:
            table[raw] = (exact[key], "exact")
            continue
        if (policy == "legacy" or mode != "M0") and normalize_label(raw) in aliases:
            canonical = aliases[normalize_label(raw)]
            table[raw] = (exact[normalize(canonical)], "alias")
            continue
        if policy == "legacy" and mode in ("M1", "M2") and fuzzy_enable:
            close = difflib.get_close_matches(key, list(exact), n=1, cutoff=fuzzy_cutoff)
            if close:
                table[raw] = (exact[close[0]], "fuzzy")
                continue
        table[raw] = (None, "unmapped")
    return table


def align_predictions(
    predictions: list[dict], categories: list[dict], config: dict, semantic_encoder=None
) -> tuple[list[dict], dict]:
    e = config["evaluation"]
    policy = e["mapping_policy"]
    normalize = normalize_label if policy == "legacy" else standard_normalize
    # Match the first raw representative per normalized label used by the historical mapper.
    representatives = {}
    for p in predictions:
        raw = str(p["label"]).strip()
        representatives.setdefault(normalize(raw), raw)
    raw_labels = list(representatives.values())
    table = lexical_lookup(raw_labels, categories, e["map_mode"], policy, e["fuzzy_enable"], e["fuzzy_cutoff"])
    need = [s for s in raw_labels if table[s][0] is None and normalize(s)]
    similarities = {}
    if e["map_mode"] == "M2" and need:
        if semantic_encoder is None:
            import open_clip, torch

            model, _, _ = open_clip.create_model_and_transforms(
                config["inference"]["clip_arch"],
                pretrained=config["paths"]["clip_checkpoint"],
                device=config["inference"]["device"],
                force_quick_gelu=True,
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer(config["inference"]["clip_arch"])

            def semantic_encoder(texts):
                templates = ["{}", "a photo of a {}", "a photo of the {}", "a {}"]
                batch = e["clip_batch"]
                return np.concatenate(
                    [
                        _encode_text_batch(
                            model, tokenizer, texts[i : i + batch], templates, config["inference"]["device"]
                        )
                        for i in range(0, len(texts), batch)
                    ]
                )

        cat_emb = semantic_encoder([c["name"] for c in categories])
        for start in range(0, len(need), e["clip_batch"]):
            batch = need[start : start + e["clip_batch"]]
            sims = semantic_encoder(batch) @ cat_emb.T
            for raw, sim in zip(batch, sims):
                j = int(sim.argmax())
                v = float(sim[j])
                similarities[raw] = v
                if e["clip_sim_thr"] > 0 and v < e["clip_sim_thr"]:
                    continue
                table[raw] = (int(categories[j]["id"]), "clip")
    out = []
    sources = Counter()
    unmapped = Counter()
    for p in predictions:
        raw = representatives[normalize(str(p["label"]).strip())]
        cid, src = table[raw]
        if cid is None:
            unmapped[raw] += 1
            continue
        # Preserve every debug field; category_id and alignment provenance are additive.
        row = {**p, "category_id": cid, "align_src": src}
        if raw in similarities:
            row["align_clip_sim"] = similarities[raw]
        out.append(row)
        sources[src] += 1
    return out, {
        "map_mode": e["map_mode"],
        "mapping_policy": policy,
        "total_pred": len(predictions),
        "kept_pred": len(out),
        "dropped_pred": len(predictions) - len(out),
        "by_source": dict(sources),
        "top_unmapped": unmapped.most_common(50),
        "clip_similarities": similarities,
    }
