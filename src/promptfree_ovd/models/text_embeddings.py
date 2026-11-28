"""Original five-template support embedding functions."""

import torch
import open_clip


def build_text_embeds(model, arch, names, device, prompt_ens=1, dtype=torch.float16):
    tokenizer = open_clip.get_tokenizer(arch)
    templates = (
        ["{}", "a photo of a {}", "a close-up photo of a {}", "a small {}", "a large {}"] if prompt_ens else ["{}"]
    )
    texts = []
    seg = [0]
    for w in names:
        for tplt in templates:
            texts.append(tplt.format(w))
        seg.append(len(texts))
    amp = device.type == "cuda" and dtype == torch.float16
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=amp, dtype=torch.float16):
        te = tokenizer(texts).to(device)
        E = model.encode_text(te)
        E = E / E.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    d = E.shape[-1]
    T = torch.zeros((len(names), d), device=E.device, dtype=E.dtype)
    for i in range(len(names)):
        s, e = seg[i], seg[i + 1]
        T[i] = E[s:e].mean(dim=0)
    return (T / T.norm(dim=-1, keepdim=True).clamp(min=1e-12)).to(dtype=dtype)


def build_text_embeds_aliases(model, arch, base_names, alias_dict, device, prompt_ens=1, dtype=torch.float16):
    tokenizer = open_clip.get_tokenizer(arch)
    templates = (
        ["{}", "a photo of a {}", "a close-up photo of a {}", "a small {}", "a large {}"] if prompt_ens else ["{}"]
    )
    out_vecs = []
    amp = device.type == "cuda" and dtype == torch.float16
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=amp, dtype=torch.float16):
        for cname in base_names:
            aliases = alias_dict.get(cname, [cname])
            alias_vecs = []
            for alias in aliases:
                texts = [t.format(alias) for t in templates]
                te = tokenizer(texts).to(device)
                E = model.encode_text(te)
                E = E / E.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                alias_vecs.append(E.mean(dim=0))
            v = torch.stack(alias_vecs, dim=0).mean(dim=0)
            v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            out_vecs.append(v)
    T = torch.stack(out_vecs, dim=0).to(device)
    return T.to(dtype=dtype)
