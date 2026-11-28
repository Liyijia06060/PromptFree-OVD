# Experiment interface and lifecycle

```console
python -m promptfree_ovd.cli list
python -m promptfree_ovd.cli show C1
python -m promptfree_ovd.cli run C1 --dry-run
python -m promptfree_ovd.cli run C1
python -m promptfree_ovd.cli run A3
python -m promptfree_ovd.cli sweep A12 --dry-run
python -m promptfree_ovd.cli sweep A12
python -m promptfree_ovd.cli sweep A13
```

B0-B5/C1 preserve the [parameter records](historical_commands.json) plus source defaults. A1-A11 inherit C1. A9/A11c alias defaults, with no invented independent history. A12 has five caps; A13 has three coupled thresholds. Every member uses the ordinary run lifecycle and its own ID.

Use `--set inference.t=0.04`, `--dataset lvis`, or `--backbone yolov10s`. Unknown keys/ranges fail. XB_yolov10s_B0/C1 and XB_yolov8n_B0/C1 are registered. XD_lvis_C1 keeps the generic lexicon; XD_lvis_adapted_C1 explicitly changes vocabulary.

```console
python -m promptfree_ovd.cli run M0 --from-run C1
python -m promptfree_ovd.cli run M1 --from-run C1
python -m promptfree_ovd.cli run M2 --from-run C1
python -m promptfree_ovd.cli run M0 --from-run C1 --set evaluation.mapping_policy=standard
```

Prefer a concrete source run directory when several runs exist. Match `runtime.limit` and every inference setting. Model/index/image bytes, code digest and environment must match. M3 needs independent restricted inference.

```console
python -m promptfree_ovd.cli run C1 --stage infer
python -m promptfree_ovd.cli run C1 --stage align --resume outputs/C1/RUN_DIRECTORY
python -m promptfree_ovd.cli run C1 --stage evaluate --resume outputs/C1/RUN_DIRECTORY
```

Replace RUN_DIRECTORY with the printed path. Explicit directories allow failed partial runs to resume. New runs get unique time/UUID paths. Per-image checkpoints include empty results; completed outputs and checkpoints are hashed. A changed resource/configuration or corrupt checkpoint is rejected. Inspect the recorded PID before removing a stale lock.

Each run saves config_resolved.yaml, manifest.json, exact argv, UTC timestamps, packages/platform/GPU, code digest/commit, model/lexicon/image hashes, selected IDs, stage state and errors. Full runs add open_words.json, efficiency.json, aligned predictions, alignment stats, metrics, report, summary/bins/curve/class CSV and run.log. Private run paths remain ignored by Git.

```console
python -m promptfree_ovd.cli compare B0 C1 --csv outputs/comparison.csv --markdown outputs/comparison.md
python -m promptfree_ovd.cli results C1
```

Paper experiment scores and internal run records are not distributed pending formal publication. The comparison commands read only your local runs. Missing measurements are not_run; paper tables are never substituted. Check dataset scopes and image counts before interpreting comparisons. Managed execution is single-process; legacy NCCL code remains available but distributed resume and multi-GPU validation are not claimed.

## Configuration verification

`python scripts/verify_release.py` checks all 47 registered interfaces (53 expanded plans), explicit historical B0-B5/C1 flags and A-series deltas. Both `--dataset lvis` and `--set dataset=lvis` select the LVIS evaluator. A9/A11c retain C1 defaults. All full configurations are available, but their results are not reproduced by interface tests.

COCO-O domains are cartoon, handmake, painting, sketch, tattoo and weather; use the corresponding `XD_cocoo_DOMAIN_OPENONLY` profile. COCO-C is separate and requires its own corruption resources. No domain is silently substituted.

For no-GT batch inference use `predict --images images --config C1`. The directory is searched recursively, `images.json` records deterministic IDs, and only inference runs. `proposals` exports raw YOLO candidates and `visualize` renders a selected stored image; see the README for examples. `results` and `compare` read completed managed runs with manifests; arbitrary old research folders are not silently treated as compatible runs.

Third-party model loading can mutate CUDA environment variables and Python import paths. Use fresh CLI processes with identical resource/configuration settings for mapping and resume. Cache fingerprint checks intentionally reject changed code, resources or execution environments.
