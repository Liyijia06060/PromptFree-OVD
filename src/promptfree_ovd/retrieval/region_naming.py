"""Numerical kernel migrated from yuan10.py; legacy arithmetic and ordering retained."""

from __future__ import annotations
import torch


def match_regions(rE, T_img, T80, TNEG, prior_tag, glob_boost, args, temperature: float, amp_enabled: bool):
    with torch.autocast(device_type="cuda", enabled=amp_enabled, dtype=torch.float16):
        # open-vocab logits on selected lexicon
        logits_img = (rE @ T_img.to(dtype=rE.dtype).t()) / temperature
        if int(args.ram_enable) == 1:
            logits_img = (
                logits_img
                + float(args.ram_alpha) * prior_tag.view(1, -1)
                + float(args.ram_beta) * glob_boost.view(1, -1)
            )

        probs_img = torch.softmax(logits_img.float(), dim=1)
        top1v, top1i = torch.max(logits_img, dim=1)  # top1 logit (open)
        p1 = probs_img.gather(1, top1i.view(-1, 1)).squeeze(1)  # clip_p1

        # semantic suppression for open margin (logit unit)
        Ssim = (T_img @ T_img.t()).to(dtype=logits_img.dtype)
        S_top1 = Ssim.index_select(0, top1i)
        _mask = S_top1 >= float(args.sem_tau)
        comp32 = logits_img.float().masked_fill(_mask, float("-inf")).max(dim=1).values
        comp = comp32.to(logits_img.dtype)
        margin_open_logit = top1v - comp

        # COCO80 scoring
        logits80 = (rE @ T80.to(dtype=rE.dtype).t()) / temperature
        probs80 = torch.softmax(logits80.float(), dim=1)
        p80 = probs80.max(dim=1).values
        top2v80, _ = torch.topk(logits80.float(), k=2, dim=1)
        v1_80 = top2v80[:, 0]
        v2_80 = top2v80[:, 1]
        margin80 = v1_80 - v2_80
        best80_idx = torch.argmax(logits80, dim=1)

        # negative/background margin in logit unit
        if TNEG is not None:
            logits_neg = (rE @ TNEG.to(dtype=rE.dtype).t()) / temperature
            max_neg = logits_neg.max(dim=1).values
            neg_margin_logit = top1v - max_neg
        else:
            max_neg = None
            neg_margin_logit = None

    return {
        "top1v": top1v,
        "top1i": top1i,
        "p1": p1,
        "comp": comp,
        "margin_open_logit": margin_open_logit,
        "p80": p80,
        "margin80": margin80,
        "best80_idx": best80_idx,
        "max_neg": max_neg,
        "neg_margin_logit": neg_margin_logit,
    }
