"""Numerical kernel migrated from yuan10.py; legacy arithmetic and ordering retained."""

from __future__ import annotations
import cv2
import numpy as np
import torch
from .preprocessing import _expand_xyxy, _crop_resize_cv2_rgb, _to_tensor_and_normalize


def encode_regions(bgr, boxes_xyxy, model, args, dev, model_dtype, MEAN, STD, size_s: int, amp_enabled: bool):
    H_img, W_img = bgr.shape[:2]
    R = len(boxes_xyxy)
    bs = max(1, int(args.roi_bs))
    feats = []
    with torch.autocast(device_type="cuda", enabled=amp_enabled, dtype=torch.float16):
        for st in range(0, R, bs):
            ed = min(R, st + bs)
            batch_rgb = np.empty((ed - st, size_s, size_s, 3), dtype=np.uint8)
            for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy[st:ed]):
                area_ratio = ((x2 - x1) * (y2 - y1)) / float(W_img * H_img + 1e-6)
                if area_ratio < 0.01:
                    e = max(float(args.crop_expand), 0.08)
                elif area_ratio < 0.04:
                    e = max(float(args.crop_expand), 0.04)
                else:
                    e = float(args.crop_expand)

                ex1, ey1, ex2, ey2 = _expand_xyxy(x1, y1, x2, y2, e, W_img, H_img)
                roi_rgb = _crop_resize_cv2_rgb(bgr, ex1, ey1, ex2, ey2, size_s)

                if int(args.roi_sharpen) == 1 and area_ratio < 0.02:
                    blur = cv2.GaussianBlur(roi_rgb, (0, 0), 1.0)
                    roi_rgb = cv2.addWeighted(roi_rgb, 1.5, blur, -0.5, 0)

                batch_rgb[i] = roi_rgb

            crops = _to_tensor_and_normalize(batch_rgb, dev, model_dtype, MEAN, STD)
            fe = model.encode_image(crops)
            fe = fe / fe.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            feats.append(fe)

    rE = torch.cat(feats, dim=0)

    tiny_enc = 0
    if float(args.tiny_area_ratio) > 0.0:
        tiny_thr = float(args.tiny_area_ratio)
        tiny_expand = float(args.tiny_expand)
        tiny_alpha = float(args.tiny_feat_alpha)
        tiny_alpha = max(0.0, min(1.0, tiny_alpha))

        wh = np.maximum(boxes_xyxy[: rE.shape[0], 2:4] - boxes_xyxy[: rE.shape[0], 0:2], 1.0)
        area = wh[:, 0] * wh[:, 1]
        area_ratio_np = area / float(W_img * H_img + 1e-6)
        tiny_idx_np = np.nonzero(area_ratio_np < tiny_thr)[0]
        tiny_enc = int(tiny_idx_np.size)

        if tiny_enc > 0:
            batch_rgb_tiny = np.empty((tiny_enc, size_s, size_s, 3), dtype=np.uint8)
            for ii, bid in enumerate(tiny_idx_np):
                x1, y1, x2, y2 = boxes_xyxy[bid]
                ex1, ey1, ex2, ey2 = _expand_xyxy(x1, y1, x2, y2, tiny_expand, W_img, H_img)
                batch_rgb_tiny[ii] = _crop_resize_cv2_rgb(bgr, ex1, ey1, ex2, ey2, size_s)

            crops_tiny = _to_tensor_and_normalize(batch_rgb_tiny, dev, model_dtype, MEAN, STD)
            with torch.autocast(device_type="cuda", enabled=amp_enabled, dtype=torch.float16):
                fe_tiny = model.encode_image(crops_tiny)
                fe_tiny = fe_tiny / fe_tiny.norm(dim=-1, keepdim=True).clamp(min=1e-12)

            idx_t = torch.from_numpy(tiny_idx_np).to(device=dev, dtype=torch.long)
            base_feat = rE.index_select(0, idx_t)
            fused = tiny_alpha * base_feat + (1.0 - tiny_alpha) * fe_tiny.to(dtype=base_feat.dtype)
            fused = fused / fused.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            rE.index_copy_(0, idx_t, fused)

    return rE, tiny_enc
