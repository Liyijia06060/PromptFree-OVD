"""Create a NEW index from an explicit word list; never claim it is the original lexicon."""

from pathlib import Path
import numpy as np
from promptfree_ovd.utils.io import write_json
from .lexical_index import validate_assets


def build_index(config: dict, output: str, vocab_file: str | None, coco80: bool = False) -> Path:
    if bool(vocab_file) == bool(coco80):
        raise ValueError("Specify exactly one of --vocab or --coco80")
    import torch, faiss
    from promptfree_ovd.models.clip_encoder import load_clip
    from promptfree_ovd.models.text_embeddings import build_text_embeds
    from promptfree_ovd.gating.coco_prototypes import COCO80_NAMES

    vocab = (
        list(COCO80_NAMES)
        if coco80
        else [s.strip() for s in Path(vocab_file).read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    )
    if not vocab or len(set(vocab)) != len(vocab):
        raise ValueError("Word list must be nonempty and unique")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    a = config["inference"]
    dev = torch.device(a["device"])
    half = dev.type == "cuda" and a["fp16"] == 1
    model = load_clip(a["clip_arch"], config["paths"]["clip_checkpoint"], dev, half)
    vectors = []
    for i in range(0, len(vocab), 64):
        vectors.append(
            build_text_embeds(
                model, a["clip_arch"], vocab[i : i + 64], dev, a["prompt_ens"], torch.float16 if half else torch.float32
            )
            .detach()
            .float()
            .cpu()
            .numpy()
        )
    t = np.concatenate(vectors).astype(np.float32)
    index = faiss.IndexFlatIP(t.shape[1])
    index.add(t)
    (out / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    np.save(out / "T.npy", t)
    faiss.write_index(index, str(out / "index.faiss"))
    write_json(
        out / "meta.json",
        {
            "kind": "coco80_restricted" if coco80 else "newly_generated_custom",
            "arch": a["clip_arch"],
            "checkpoint": config["paths"]["clip_checkpoint"],
            "prompt_ens": a["prompt_ens"],
            "not_original_generic_lexicon": True,
        },
    )
    validate_assets(out)
    return out.resolve()
