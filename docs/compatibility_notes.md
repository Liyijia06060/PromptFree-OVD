# Compatibility and evidence boundaries

Five original scripts are preserved with SHA256. Managed inference calls modular functions, not the legacy main.

| Topic | Historical behavior | New behavior/status |
|---|---|---|
| Final score | Always p1*objectness | Preserved; A11 changes gate support only |
| Calibration | Clamp multiplier, not final score | Preserved; differs from manuscript Eq. 17 |
| ROI boundaries | W-1/H-1 clamp, exclusive slicing | Preserved |
| Empty optional prefilter | Keeps original proposals | Preserved quirk |
| Missing lexicon | Can silently fall back to COCO80 | Managed runs fail; raw legacy fallback retained |
| FAISS disabled | Can change vocabulary through fallback | Managed dense retrieval retains explicit vocabulary |
| M0 | Normalized exact + aliases | Default legacy preserved; standard is exact only |
| M1 | Exact + aliases + fuzzy | Legacy preserved; standard removes fuzzy |
| M2 | M1 + four-template CLIP text NN | Mapping policy explicit; thresholds retained |
| Debug fields after alignment | Whitelist drops fields; null numeric fields become zero | Preserve all fields/nulls; category/score semantics maintained |
| Non-numeric image filenames | Can silently skip without GT | Deterministic manifest IDs; no GT needed |
| Corrupt JSON | Some readers silently skip records | Public I/O rejects corruption |
| Resume | Only written detections imply processed images | Per-image checkpoint includes empty outputs and checksums |
| Timing | Counts only successful final loop paths | Counts every processed image; new per-image timing schema |
| LVIS text NN | Entire taxonomy encoded together | Bounded batches, same formulas/templates; bitwise mapping parity unverified |
| LVIS AP units | Original script writes percent | New JSON uses fractions; display tables multiply by 100 |
| LVIS np.float | Fails on modern NumPy | Isolated accumulate namespace restores builtin float alias; no global/library edits |
| Empty LVIS predictions | Old constructor fails | Empty official LVISResults supported |
| Risk bins | Source uses curve_field despite binsObj run names | Default score retained; objectness bins require explicit setting |
| Risk scope | Computed after projection | Legacy hallu retained; raw_open_hallu separately includes unmapped labels |
| DDP | NCCL/Linux, distributed resume disabled | Raw legacy source retained; managed runner single-process; multi-GPU unverified |

The manuscript says COCO-C, but Word commands/local resources show COCO-O's six domains. COCO-C is separately registered as resource blocked. The manuscript's fixed generic vocabulary claim is distinct from the available LVIS-specific 1203-class resource; the adapted experiment is explicitly labeled.

The early Word LVIS block calls COCO scripts; later commands call dedicated LVIS scripts. New LVIS evaluation always uses the official LVIS API and is not claimed identical to the early route. VOC/KITTI use existing COCO80 conversions, not native official protocols.

Local checkpoint loading explicitly retains OpenAI QuickGELU. The existing state dict has correct ViT-L/14@336 geometry and a recorded SHA256, but its official distribution identity is unconfirmed. Numerical comparisons require matching weights and the documented loader adaptation; original source remains unchanged.

See [verification procedures](verification.md) for checks and limitations. Independent GPU runs can differ in proposals; full-dataset, Linux and multi-GPU equivalence are not established. Legacy JSON may include Infinity in suppressed-competitor debug margins; scores and boxes must remain finite.

## Preserved distributed entry point

On a Linux host with NCCL and multiple GPUs, the unverified legacy route is:

```console
torchrun --standalone --nproc_per_node=2 scripts/legacy_ddp.py --config C1 --paths configs/paths.local.yaml --output outputs/legacy_ddp_new_run
```

The wrapper expands the registered inference flags, records the resolved config, points at external implementation/resources and runs the unchanged legacy file. It preserves rank sharding and rank-output merge. Distributed resume remains disabled as in the original. This route does not use managed stage/cache guarantees; do not claim it was tested on this single-GPU Windows machine. Use fresh output paths. Original pbar/progress/profile flags are honored on this route; managed runs always keep lifecycle logs and per-image timing records.

## Configuration and run lifecycle

Dataset overrides now update the corresponding evaluation profile; `--set dataset=lvis` previously retained the COCO evaluator. Metadata writes for resumed runs now occur after acquiring the exclusive run lock. The default offline environment is applied before hashing so repeated calls in one Python process use the same effective environment. Mapping experiments without a source fail before creating a run directory. These changes do not alter proposal, ROI, retrieval, gating, scoring or NMS arithmetic. Check procedures and their limits are in [verification](verification.md).

The source digest participates in cache identity. Older runs remain historical evidence and are not silently reused after an implementation change. The loader uses the explicitly configured YOLO source checkout; installed `ultralytics` package metadata alone does not identify the code actually loaded.

Third-party YOLO loading can mutate `CUDA_VISIBLE_DEVICES`, `CUBLAS_WORKSPACE_CONFIG` and the Python import path. A later in-process call may therefore have a different environment fingerprint and correctly refuse reuse. For repeatable mapping/resume, invoke each public CLI command in a fresh process with the same explicit environment. This applies to both legacy and standard M0/M1/M2 mapping policies; fingerprint checks remain enforced.
