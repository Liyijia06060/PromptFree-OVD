# Verification procedures and reproducibility limits

This document describes how to check the implementation. Paper scores, historical predictions, internal run summaries and measured performance comparisons are not distributed pending formal publication. No full-paper reproduction claim is made.

## Source, configuration and resources

```console
python scripts/verify_release.py
python -m promptfree_ovd.cli check-assets
python -m promptfree_ovd.cli run B0 --dry-run
python -m promptfree_ovd.cli run C1 --dry-run
python -m promptfree_ovd.cli run A3 --dry-run
python -m promptfree_ovd.cli sweep A12 --dry-run
python -m promptfree_ovd.cli sweep A13 --dry-run
```

The public verifier checks legacy SHA256, configuration inheritance, preserved parameter records, ablation deltas, documentation links and README CLI syntax. These are software checks, not benchmark evaluations. The asset check validates vocabulary count, embedding dimension, normalization, FAISS row order and file hashes; it requires FAISS. The optional `--all` asset check additionally requires the separate LVIS bundle.

## Unit tests and packaging

```console
python -m pytest -q --basetemp .pytest-tmp
python -m ruff check src tests
python -m build
```

Unit tests construct synthetic examples for feature processing, HAG, scoring, NMS, taxonomy projection, official evaluator interfaces and run lifecycle behavior. Their expected metric values describe test fixtures, not real experiments. Optional-dependency skips do not validate GPU inference. Source archives retain the original code and comparison tools; wheels include runtime modules, configurations and the generic lexicon.

## Numerical comparison with real resources

```console
python scripts/verify_equivalence.py --images images --paths configs/paths.local.yaml --limit 3 --output outputs/equivalence.json
```

This requires trusted YOLO/CLIP checkpoints and the generic lexicon. It compares the original per-image numerical body with the modular pipeline using identical YOLO proposals. Shared proposals isolate downstream arithmetic; they do not establish bitwise equality between independent detector runs or full-dataset paper reproduction. GPU kernels, precision settings and dependency versions can affect numerical behavior.

Generated predictions, metrics, figures and logs belong under ignored `outputs/` and should not be added to public documentation before results are released.

## Reproduction boundaries

- Full COCO/LVIS evaluations, cross-backbone comparisons and ablation sweeps are not claimed reproduced by this release.
- Historical execution provenance is not fully reconciled with the manuscript. Parameter records establish settings, not executed results.
- COCO-C data and corruption-generation provenance are unavailable here; COCO-O is a distinct dataset and is not a substitute.
- Fixed generic and LVIS-adapted lexicons are separate protocols. The original generic files are included; LVIS adaptation resources remain external.
- VOC/KITTI profiles use COCO80 conversions with incomplete conversion provenance, not native benchmark evaluation.
- Linux, remote GitHub Actions, a fresh GPU dependency stack and multi-GPU behavior remain unverified. Managed execution is single-process; the legacy NCCL entry point is retained without a multi-GPU guarantee.
- Exact historical checkpoint identity and the upstream YOLO source revision remain unresolved. See [installation](reproduction.md), [compatibility](compatibility_notes.md) and [dataset protocols](datasets.md).

The official LVIS package may emit a deprecated `logger.warn` warning and a result-format notice. Third-party YOLO loading may alter CUDA environment variables and import paths; use fresh CLI processes for compatible cache reuse. Resource and environment identity checks must not be bypassed.
