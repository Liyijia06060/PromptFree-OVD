"""Validate vocabulary, embeddings and FAISS order without silent fallback."""

from __future__ import annotations
from pathlib import Path
import hashlib
import numpy as np


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def validate_assets(directory: str | Path, expected_dim: int = 768, check_index: bool = True) -> dict:
    root = Path(directory)
    required = ["vocab.txt", "T.npy", "index.faiss"]
    missing = [n for n in required if not (root / n).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete lexicon {root}: {missing}; no COCO fallback is allowed")
    vocab = [s.strip() for s in (root / "vocab.txt").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    t = np.load(root / "T.npy", allow_pickle=False)
    if not vocab:
        raise ValueError("Vocabulary must contain at least one word")
    if t.ndim != 2 or t.shape != (len(vocab), expected_dim):
        raise ValueError(f"Vocabulary/features disagree: {len(vocab)}, {t.shape}, expected dim={expected_dim}")
    if len(set(vocab)) != len(vocab):
        raise ValueError("Duplicate vocabulary entries")
    if not np.isfinite(t).all():
        raise ValueError("Nonfinite embeddings")
    error = float(np.abs(np.linalg.norm(t.astype(np.float32), axis=1) - 1).max())
    if error > 0.005:
        raise ValueError(f"Text vectors are not normalized: max norm error={error}")
    result = {
        "count": len(vocab),
        "dimension": expected_dim,
        "dtype": str(t.dtype),
        "max_norm_error": error,
        "files": {n: sha256(root / n) for n in required},
        "index_checked": False,
    }
    if check_index:
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("FAISS is required to verify index order; install faiss-cpu or the inference extra") from exc

        index = faiss.read_index(str(root / "index.faiss"))
        if index.d != expected_dim or index.ntotal != len(vocab):
            raise ValueError("FAISS dimension/count mismatch")
        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("Expected inner-product FAISS index")
        try:
            reconstructed = index.reconstruct_n(0, index.ntotal)
        except RuntimeError as e:
            raise ValueError("Cannot certify vector order for this index; use reconstructable index") from e
        if not np.allclose(reconstructed, t, atol=2e-5, rtol=1e-4):
            raise ValueError("FAISS vector order/content differs from T.npy")
        result.update(index_checked=True, index_type=type(index).__name__)
    for n in ["lexicon_to_lvis_cat.npy", "lexicon_to_lvis_sim.npy"]:
        if (root / n).exists():
            values = np.load(root / n, allow_pickle=False)
            if values.shape != (len(vocab),):
                raise ValueError(f"{n}: invalid shape")
            result["files"][n] = sha256(root / n)
            if n.endswith("cat.npy") and (not np.issubdtype(values.dtype, np.integer) or np.any(values <= 0)):
                raise ValueError("Invalid LVIS category IDs")
            if n.endswith("sim.npy") and not np.isfinite(values).all():
                raise ValueError("Invalid LVIS similarity values")
    return result


class LexicalIndex:
    def __init__(self, directory: str, device, dtype, use_gpu: bool = False, enabled: bool = True):
        import torch, faiss

        self.report = validate_assets(directory)
        root = Path(directory)
        self.vocab = [s.strip() for s in (root / "vocab.txt").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        self.embeddings = torch.tensor(
            np.load(root / "T.npy").astype(np.float32), dtype=torch.float32, device=device
        ).to(dtype=dtype)
        self.index = faiss.read_index(str(root / "index.faiss")) if enabled else None
        self.gpu = False
        self.resources = None
        if enabled and use_gpu and device.type == "cuda" and hasattr(faiss, "StandardGpuResources"):
            self.resources = faiss.StandardGpuResources()
            options = faiss.GpuClonerOptions()
            options.useFloat16 = True
            self.index = faiss.index_cpu_to_gpu(self.resources, device.index or 0, self.index, options)
            self.gpu = True
