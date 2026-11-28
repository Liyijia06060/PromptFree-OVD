# Lexical resources

| Resource | Rows | Dimension | Protocol |
|---|---:|---:|---|
| Original generic | 2260 | 768 | Fixed-vocabulary main experiment |
| Original LVIS | 1203 | 768 | Dataset-vocabulary adaptation |
| Generated COCO80 | 80 | 768 | Restricted-vocabulary M3 control |

The original generic bundle from `lexicon_ViTL14_336_openai` is included unchanged under `assets/lexicons/default` and in source/wheel distributions. Its original curation recipe is not recorded, but the supplied word order and numerical files are preserved. The separate `LVISlexicon` bundle remains external: its metadata identifies LVIS v1 validation categories, ViT-L-14-336/OpenAI and template ensembling, but does not establish redistribution permission. The checked manifests are [generic](../assets/lexicons/default/manifest.json) and [LVIS](../assets/lexicons/lvis/manifest.json).

## Exact-resource protocol

The default configuration uses the included `vocab.txt`, `T.npy` and `index.faiss` under `assets/lexicons/default`. The loader resolves this default against the repository or installed resource directory, including when invoked from another working directory. A custom `lexicons.default` override remains supported. Keep vocabulary line order unchanged. `T.npy` must be a finite normalized float32 matrix and each IndexFlatIP row must correspond to the same vocabulary/vector row.

```console
python -m promptfree_ovd.cli check-assets
python -m promptfree_ovd.cli check-assets --all
```

The first checks the selected generic resource; the second also requires LVIS. The validator compares every reconstructed FAISS vector to `T.npy` and reports SHA256. Optional LVIS mapping arrays are shape/type checked; evaluation uses annotation IDs/synonyms rather than assuming row+1 category IDs. Private source paths in `meta.json` are not published.

No separate generic-lexicon download is required. Matching YOLO/CLIP models and dataset preparation are still necessary; including the original vocabulary does not establish full paper reproduction. LVIS-adapted experiments require their separate external bundle.

## Build a new vocabulary

Create a UTF-8 text file with one legally usable, unique word or phrase per line. After preparing CLIP, run:

```console
python -m promptfree_ovd.cli build-lexicon --vocab words.txt --output assets/lexicons/custom --config C1
python -m promptfree_ovd.cli predict --images images --config C1 --set paths.lexicons.default=assets/lexicons/custom
```

Use a fresh output directory. The builder retains word order, applies the same five generic templates, normalizes embeddings, writes an inner-product index and validates its rows. Metadata explicitly marks a newly generated resource. This is a custom-vocabulary experiment; it neither recovers the original 2260-word selection nor guarantees historical vector equality.

For the restricted M3 control:

```console
python -m promptfree_ovd.cli build-lexicon --coco80 --output assets/lexicons/coco80 --config C1
python -m promptfree_ovd.cli run M3 --set runtime.limit=3
```

This uses 80 class names already present in the source. A generic bundle is not required to build it. Rights for underlying model weights and any source word list still apply. Do not report M3 or a custom index as the generic fixed-lexicon result.
