"""Load frozen CLIP with the original precision policy."""

from __future__ import annotations
import torch


def load_clip(arch: str, checkpoint: str, device, fp16: bool):
    import open_clip

    try:
        model, _, _ = open_clip.create_model_and_transforms(
            arch, pretrained=checkpoint, device=device, precision="fp16" if fp16 else "fp32", force_quick_gelu=True
        )
    except TypeError:
        model, _, _ = open_clip.create_model_and_transforms(
            arch, pretrained=checkpoint, device=device, force_quick_gelu=True
        )
        if fp16:
            model.half()
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
