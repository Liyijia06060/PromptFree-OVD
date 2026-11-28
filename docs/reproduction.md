# Installation and resources

Use Python 3.10 or later; Python 3.12 is the locally tested version. Create and activate an isolated environment, then install from the repository root:

```console
python -m pip install -e ".[dev,evaluation]"
python -m pytest -q --basetemp .pytest-tmp
python -m pip install -e ".[inference]"
```

Select a PyTorch build for your GPU using the [official installation guide](https://pytorch.org/get-started/locally/). The inference extra deliberately does not choose an Ultralytics implementation. It includes OpenCLIP, OpenCV, Torch/torchvision and CPU FAISS. CPU FAISS works with CUDA model inference; GPU FAISS is used only when its APIs are available. Package version ranges describe installation compatibility, not guaranteed numerical equivalence across versions.

## YOLO

Obtain YOLOv10n/s checkpoints from the [official YOLOv10 repository and releases](https://github.com/THU-MIG/yolov10). Install its implementation and declared dependencies in the same environment:

```console
git clone https://github.com/THU-MIG/yolov10.git third_party/yolov10
python -m pip install -e ./third_party/yolov10
```

Set `ultralytics_root: third_party/yolov10` and point `weights.yolov10n` / `weights.yolov10s` to trusted downloaded files. For YOLOv8n use its official [Ultralytics model](https://docs.ultralytics.com/models/yolov8/) and a compatible implementation. Do not install a second conflicting Ultralytics package into the same environment. The locally tested source checkout identifies itself as 8.1.34; its historical upstream revision is unconfirmed. Run manifests hash its actual Python source. An arbitrary checkout of current upstream is not certified bitwise equivalent.

The project does not vendor third-party implementations. YOLOv10's distribution declares AGPL-3.0; review its terms. Load only trusted checkpoints because historical Torch model files contain serialized Python classes.

## CLIP

Use **ViT-L-14-336**, OpenAI weights, QuickGELU. OpenCLIP's registry supplies the official download location:

```console
python -c "import open_clip; print(open_clip.download_pretrained(open_clip.get_pretrained_cfg('ViT-L-14-336', 'openai'), cache_dir='weights'))"
```

Set `clip_checkpoint` to the local path printed by that command. It downloads a large model; do this once during resource preparation. Inference fingerprints local model bytes and does not rely on a mutable download tag. The historical state dict has the expected geometry, but its upstream distribution identity remains unconfirmed; official fresh weights are not claimed byte-identical to the historical resource.

## Resource configuration

```console
python -c "import shutil; shutil.copyfile('configs/paths.example.yaml', 'configs/paths.local.yaml')"
```

Edit the copied file before running models. It defines weights, CLIP, the YOLO source root, three lexicon locations, image/annotation directories and outputs. The default generic lexicon is included and resolves from the repository or installed resources; other relative paths resolve from the command's working directory. An explicitly supplied missing `--paths` file is an error. No author-machine path is required. Follow [lexicon preparation](lexicons.md) and [dataset preparation](datasets.md).

```console
python -m promptfree_ovd.cli doctor
python -m promptfree_ovd.cli check-assets
python -m promptfree_ovd.cli run C1 --dry-run
python -m promptfree_ovd.cli run C1 --set runtime.limit=3
```

`check-assets --all` checks both generic and LVIS resources and therefore requires both bundles. Missing Torch/FAISS tests skip in a lightweight installation; that installation is not a full inference stack.

## Verification and numerical reproduction

```console
python -m pytest -q --basetemp .pytest-tmp
python -m ruff check src tests
python scripts/verify_release.py
python -m build
python scripts/verify_equivalence.py --images images --paths configs/paths.local.yaml --limit 3 --output outputs/equivalence.json
```

The last command requires real YOLO/CLIP/generic-lexicon resources. It runs the original per-image body and modular pipeline with identical real YOLO proposals and compares all output fields. It does not replace an independent full-dataset replication. Source archives include the legacy code and this verifier; wheels contain runtime modules, CLI and configuration resources.

Reference research software versions are Python 3.12.10, Torch 2.10.0.dev20250929+cu128, torchvision 0.25.0.dev20250930+cu128, OpenCLIP 3.2.0, FAISS CPU 1.12.0, pycocotools 2.0.10 and LVIS 0.5.3 on an RTX 5060 Laptop GPU. See [verification procedures](verification.md) for checks and reproduction limits. Quantitative paper results and internal run records are not distributed pending formal publication. A fresh GPU installation, Linux execution and multi-GPU correctness are not established by the lightweight installation checks.
