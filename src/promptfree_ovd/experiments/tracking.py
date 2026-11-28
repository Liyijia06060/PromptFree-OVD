"""Content-addressed provenance and exclusive run ownership."""

from __future__ import annotations
import hashlib, json, os, platform, subprocess, sys, importlib.metadata
from pathlib import Path
from datetime import datetime, timezone
from promptfree_ovd.retrieval.lexical_index import sha256
from promptfree_ovd.utils.io import read_json, write_json


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def environment() -> dict:
    packages = {}
    for name in [
        "numpy",
        "torch",
        "torchvision",
        "open_clip_torch",
        "opencv-python",
        "faiss-cpu",
        "pycocotools",
        "lvis",
        "ultralytics",
        "PyYAML",
    ]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    hardware = {}
    try:
        import torch

        hardware = {
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cudnn": torch.backends.cudnn.version(),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
    except ImportError:
        pass
    return {
        "hardware": hardware,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "environment": {
            k: os.environ.get(k)
            for k in ["CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "HF_HUB_OFFLINE", "OMP_NUM_THREADS"]
        },
    }


def code_version() -> dict:
    package = Path(__file__).resolve().parents[1]
    files = {p.relative_to(package).as_posix(): sha256(p) for p in sorted(package.rglob("*.py"))}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=package, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None
    return {"git_commit": commit, "source_digest": digest(files)}


def file_identity(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Required resource missing: {p}")
    return {"path": str(p.resolve()), "bytes": p.stat().st_size, "sha256": sha256(p)}


def inference_identity(config: dict, images: list[dict]) -> tuple[str, dict]:
    resources = {
        "yolo": file_identity(config["paths"]["weights"][config["backbone"]]),
        "images": [{"image_id": i["image_id"], **file_identity(i["path"])} for i in images],
    }
    implementation = config["paths"]["ultralytics_root"]
    if implementation:
        root = Path(implementation) / "ultralytics"
        resources["ultralytics_source"] = {
            p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob("*.py"))
        }
    if config["task"] != "closed":
        lex = Path(config["paths"]["lexicons"][config["lexicon"]])
        resources["lexicon"] = {n: file_identity(str(lex / n)) for n in ["vocab.txt", "T.npy", "index.faiss"]}
        checkpoint = config["paths"]["clip_checkpoint"]
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(
                "For reproducible runs, paths.clip_checkpoint must name a local checkpoint file (not a mutable download tag). See docs/reproduction.md."
            )
        resources["clip"] = file_identity(checkpoint)
    negative = config["inference"]["neg_words"]
    if negative.startswith("@"):
        resources["negative_words"] = file_identity(negative[1:])
    material = {
        "inference": config["inference"],
        "backbone": config["backbone"],
        "lexicon": config["lexicon"],
        "runtime": config["runtime"],
        "closed": config["task"] == "closed",
        "resources": resources,
        "code": code_version(),
        "environment": environment(),
    }
    # Git commit changes alone do not invalidate byte-identical code; source_digest does.
    material["code"].pop("git_commit", None)
    return digest(material), material


class RunLock:
    def __init__(self, path):
        self.path = Path(path) / ".run.lock"

    def __enter__(self):
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as e:
            raise RuntimeError(
                f"Run is locked: {self.path}. Check for a running process before removing a stale lock."
            ) from e
        os.write(self.fd, str(os.getpid()).encode())
        return self

    def __exit__(self, *exc):
        os.close(self.fd)
        self.path.unlink(missing_ok=True)


def verify_artifact(root: Path, manifest: dict, name: str) -> None:
    expected = manifest.get("artifacts", {}).get(name)
    if not expected or not (root / name).is_file() or sha256(root / name) != expected:
        raise ValueError(f"Cached artifact is missing or changed: {name}")
