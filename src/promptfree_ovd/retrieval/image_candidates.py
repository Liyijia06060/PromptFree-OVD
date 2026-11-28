"""Numerical kernel migrated from yuan10.py; legacy arithmetic and ordering retained."""

from __future__ import annotations
import numpy as np
import torch
from promptfree_ovd.features.preprocessing import _preprocess_full_cv2_rgb, _to_tensor_and_normalize


def select_candidates(
    bgr,
    boxes_xyxy,
    model,
    T_all,
    faiss_index,
    args,
    dev,
    model_dtype,
    MEAN,
    STD,
    size_s: int,
    temperature: float,
    amp_enabled: bool,
):
    rgb_full = _preprocess_full_cv2_rgb(bgr, size_s)
    full = _to_tensor_and_normalize(rgb_full[None, ...], dev, model_dtype, MEAN, STD)

    with torch.autocast(device_type="cuda", enabled=amp_enabled, dtype=torch.float16):
        gE = model.encode_image(full)
        gE = gE / gE.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    glob_all = (gE @ T_all.t().to(gE.dtype)) / temperature  # [1, N_all]
    cap = int(T_all.shape[0])

    if int(args.auto_topk) == 1:
        R_tmp = int(len(boxes_xyxy))
        if R_tmp <= 10:
            K_auto = int(args.topk_min)
        elif R_tmp > 30:
            K_auto = int(args.topk_max)
        else:
            K_auto = (int(args.topk_min) + int(args.topk_max)) // 2
    else:
        K_auto = int(args.topk)

    if faiss_index is not None:
        Kq = min(max(int(args.faiss_topk), K_auto), cap)
        q = gE.detach().float().cpu().numpy()
        Ii = None
        try:
            _, Ii = faiss_index.search(q, Kq)
        except Exception as e:
            if True:
                print("[FAISS] search failed -> fallback global topk:", e)
        if Ii is not None and len(Ii) > 0:
            faiss_idx = torch.tensor(Ii[0], dtype=torch.long, device=dev)
            glob_idx = torch.topk(glob_all, k=min(K_auto, cap), dim=1).indices.squeeze(0)
            idx_sel = torch.unique(torch.cat([faiss_idx, glob_idx], dim=0))
        else:
            idx_sel = torch.topk(glob_all, k=min(K_auto, cap), dim=1).indices.squeeze(0)
    else:
        idx_sel = torch.topk(glob_all, k=min(K_auto, cap), dim=1).indices.squeeze(0)

    T_img = T_all.index_select(0, idx_sel).to(dtype=gE.dtype)

    # RAM prior
    if int(args.ram_enable) == 1:
        tag_ids = torch.topk(glob_all, k=min(int(args.ram_topm), cap), dim=1).indices.squeeze(0)
        prior_tag = (idx_sel.unsqueeze(1) == tag_ids.unsqueeze(0)).any(dim=1).float()
        glob_boost = glob_all[0, idx_sel].to(dtype=gE.dtype)
    else:
        prior_tag = torch.zeros(idx_sel.numel(), device=dev, dtype=gE.dtype)
        glob_boost = torch.zeros_like(prior_tag)

    return idx_sel, T_img, prior_tag, glob_boost
