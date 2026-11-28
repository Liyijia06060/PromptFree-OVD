# PromptFree-OVD

**Training-Free and Prompt-Free Open-Vocabulary Detection via Lexical Retrieval and Hallucination-Aware Gating**

[中文](README_zh-CN.md) · [Method](docs/method.md) · [Experiments](docs/experiments.md) · [Reproduction](docs/reproduction.md) · [Verification](docs/verification.md)

PromptFree-OVD names objects without a user-supplied class list. A frozen YOLO detector proposes regions; frozen CLIP features retrieve and match words from an offline vocabulary; hallucination-aware gating (HAG) filters weakly supported detections. The output contains free-form labels, boxes, confidence scores and diagnostic evidence. Benchmark taxonomy projection is a separate evaluation step.

**Training-free** means no downstream training or fine-tuning; YOLO and CLIP are pretrained. **Prompt-free** means no user text query at inference; an offline vocabulary and generic text templates remain part of the method.

## Method

- Image-level FAISS retrieval builds candidate words from the fixed 2260-word, 768-dimensional generic lexicon.
- Scale-aware ROI crops and tiny-region refinement improve regional CLIP features.
- HAG combines open-vocabulary margins, COCO80 reliability prototypes and detector/CLIP agreement. COCO80 prototypes support gating; final names come from the selected open lexicon.
- Negative prototypes, score thresholds, class-agnostic NMS and an output budget control unsupported predictions.

```mermaid
flowchart LR
 I[Image] --> Y[Frozen YOLO proposals]
 I --> G[Frozen CLIP global features]
 L[Offline lexicon and FAISS] --> C[Candidate words]
 G --> C
 Y --> R[Scale-aware ROI and tiny refinement]
 R --> E[Frozen CLIP region features]
 C --> N[Open-vocabulary naming]
 E --> N
 E --> P[COCO80 reliability and agreement]
 N --> H[HAG and negative evidence]
 P --> H
 H --> F[Product score, NMS and output cap]
 F --> O[Free-form detections]
 O -. evaluation only .-> M[Taxonomy projection and official AP]
```

The implementation preserves the historical arithmetic. Final output score is CLIP top-1 probability multiplied by detector confidence; `score_mode` changes gate support. Calibration and some manuscript formulas differ from the supplied code. See [method details](docs/method.md) and [compatibility notes](docs/compatibility_notes.md).

## Installation

Python 3.10+ is supported by the package; local validation uses Python 3.12 on Windows. GPU inference requires a compatible PyTorch/CUDA installation. Lightweight tests do not require model weights.

```console
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash, then:

```console
python -m pip install -e ".[dev,evaluation]"
python -m pytest -q --basetemp .pytest-tmp
python -m pip install -e ".[inference]"
```

Install the official [YOLOv10 implementation](https://github.com/THU-MIG/yolov10) separately with its dependencies. Arbitrary recent Ultralytics versions are not assumed checkpoint-compatible. CPU FAISS is sufficient; GPU FAISS is optional. [Installation and model preparation](docs/reproduction.md) includes the concrete setup steps and tested versions.

## Models, lexicons and datasets

Copy `configs/paths.example.yaml` to `configs/paths.local.yaml`, then set the resource paths. The bundled default lexicon is resolved from the repository or installed package resources. Other relative paths are resolved from the working directory. Local configuration is ignored by Git.

| Resource | Preparation |
|---|---|
| YOLOv10n/s or YOLOv8n | Trusted official checkpoint and compatible implementation; see [models](docs/reproduction.md) |
| CLIP ViT-L/14@336 | OpenAI weights through [OpenCLIP](https://github.com/mlfoundations/open_clip); configure a local file |
| Original generic lexicon | Included at `assets/lexicons/default`: original `vocab.txt`, `T.npy`, `index.faiss` and SHA256 manifest |
| LVIS lexicon | Separate 1203-class adaptation resource; not the fixed generic protocol |
| Custom or COCO80 lexicon | Build from an explicit word list; this is not the original paper vocabulary |
| Evaluation data | Official [COCO](https://cocodataset.org/#download), [LVIS](https://www.lvisdataset.org/) or documented converted datasets |

The original 2260-word generic lexicon is included unchanged in the repository and distribution packages; no separate lexicon download is needed for the main protocol. YOLO/CLIP weights and evaluation data still need preparation. The separate LVIS-adapted bundle is not included. See [lexicon preparation](docs/lexicons.md) and [dataset protocols](docs/datasets.md).

## Quick start

```console
python -m promptfree_ovd.cli --help
python -m promptfree_ovd.cli list
python -m promptfree_ovd.cli show C1
python -m promptfree_ovd.cli doctor
python -m promptfree_ovd.cli check-assets
python -m promptfree_ovd.cli run C1 --dry-run
```

`doctor` reports available dependencies and files; exit success means the diagnostic completed. `check-assets` requires FAISS and verifies vocabulary count, dimension, normalization and index order. `--all` additionally checks the optional LVIS bundle. Listing and dry-run need no model files.

## Inference and visualization

Replace the image paths below with your own files. Single-image and recursive directory prediction require no annotations or category list:

```console
python -m promptfree_ovd.cli predict --image images/example.jpg --config C1
python -m promptfree_ovd.cli predict --images images --config C1
python -m promptfree_ovd.cli proposals --images images --config C1 --output outputs/proposals.json
```

Each prediction run prints its unique output directory. `open_words.json` contains xywh boxes, labels, scores and gate diagnostics; `images.json` maps IDs to files. `proposals` exports raw detector candidates before lexical matching and only loads YOLO.

```console
python -m promptfree_ovd.cli visualize --run outputs/C1/RUN_DIRECTORY --image-id 0 --output outputs/detection.png
```

Replace `RUN_DIRECTORY` and the image ID using the actual run manifest. Visualization uses stored predictions, including any false detections. No synthetic example predictions are shipped.

## Evaluation and experiments

```console
python -m promptfree_ovd.cli run B0 --set runtime.limit=3
python -m promptfree_ovd.cli run C1 --set runtime.limit=3
python -m promptfree_ovd.cli run A3 --set runtime.limit=3
python -m promptfree_ovd.cli sweep A12 --dry-run
python -m promptfree_ovd.cli sweep A13 --dry-run
python -m promptfree_ovd.cli results C1
python -m promptfree_ovd.cli compare B0 C1 --csv outputs/comparison.csv
```

Remove `runtime.limit` to evaluate the full configured split. The 47 profiles cover B0-B5/C1, C0, A1-A13 variants, M0-M3, three backbones and dataset protocols. A9/A11c are C1 defaults. M0/M1/M2 can reuse matching C1 predictions; M3 reruns inference with a restricted vocabulary. Independent inference, alignment, evaluation and resume commands are in [experiments](docs/experiments.md).

COCO uses the official COCO API. LVIS uses official LVISEval, including APr/APc/APf. VOC/KITTI profiles use existing COCO80 conversions rather than native benchmark protocols. COCO-O's six domains and COCO-C are distinct; COCO-C data must be supplied separately.

`HOR=HAL/Pred` and `FPPI=HAL/evaluated_images` are geometric diagnostics at IoU 0.5, distinct from official AP matching. Reports distinguish mapped predictions from raw open-vocabulary outputs. [Metric definitions](docs/hallucination_metrics.md).

## Experimental status and reproduction limits

Quantitative paper results are withheld pending formal publication. This repository provides the implementation, experiment configurations and evaluation procedures without reporting benchmark scores or claiming that the full paper has been reproduced.

The original generic lexicon is included. Exact reproduction also requires matching model checkpoints, dependency versions and dataset protocols. Historical run provenance is not fully reconciled with the manuscript; COCO-C resources and VOC/KITTI conversion provenance remain incomplete. Generic and LVIS-adapted vocabularies define separate protocols.

[Verification procedures](docs/verification.md) describe configuration checks, synthetic unit tests and comparisons with shared proposals. Small-sample execution and shared-proposal comparisons do not establish full-dataset reproduction. Linux/remote CI and multi-GPU execution remain unverified; the managed runner is single-process.

## Citation and license

Bibliographic metadata is pending author confirmation; no DOI or publication status is asserted.

```bibtex
@misc{promptfreeovd,
  title = {Training-Free and Prompt-Free Open-Vocabulary Detection via Lexical Retrieval and Hallucination-Aware Gating},
  note = {Manuscript; bibliographic metadata pending author confirmation}
}
```

A project license has not yet been granted. Public release requires the rights holders' approval; see [license status](LICENSE_STATUS.md). YOLOv10/Ultralytics, CLIP/OpenCLIP, FAISS, PyTorch, COCO/LVIS APIs, model weights and datasets retain their own terms. No model weights, dataset images or private manuscript are distributed.
