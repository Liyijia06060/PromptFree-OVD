"""Inference -> projection -> official evaluation, with auditable stage reuse."""

from __future__ import annotations
import contextlib, copy, json, os, sys, traceback, uuid
from pathlib import Path
from .tracking import now, digest, environment, code_version, inference_identity, RunLock, verify_artifact
from promptfree_ovd.utils.io import read_json, write_json, read_predictions, validate_predictions
from promptfree_ovd.retrieval.lexical_index import sha256, validate_assets
from promptfree_ovd.evaluation.datasets import image_manifest, subset_annotations


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()
        return len(text)

    def __getattr__(self, name):
        return getattr(self.streams[0], name)

    def flush(self):
        for s in self.streams:
            s.flush()


def find_run(reference: str, outputs: str = "outputs", stage: str = "infer") -> Path:
    direct = Path(reference)
    if (direct / "manifest.json").is_file():
        return direct.resolve()
    candidates = sorted((Path(outputs) / reference).glob("run_*/manifest.json"), reverse=True)
    for p in candidates:
        if read_json(p).get("stages", {}).get(stage) == "complete":
            return p.parent.resolve()
    raise FileNotFoundError(f"No run with completed {stage} stage for {reference}")


def plan(config: dict, image: str | None = None) -> dict:
    ds = config["paths"]["datasets"][config["dataset"]]
    return {
        "experiment": config["id"],
        "pipeline": ["infer"]
        if image
        else ["infer", "align", "evaluate"]
        if config["task"] != "mapping"
        else ["reuse inference", "align", "evaluate"],
        "image": image,
        "images": image or ds["images"],
        "annotations": None if image else ds["annotations"],
        "config": config,
        "command_argv": list(getattr(sys, "orig_argv", [sys.executable, *sys.argv])),
        "executes_gpu": False,
    }


def doctor(config: dict) -> dict:
    import importlib.util

    ds = config["paths"]["datasets"][config["dataset"]]
    resources = {
        "yolo": config["paths"]["weights"][config["backbone"]],
        "clip_checkpoint": config["paths"]["clip_checkpoint"],
        "images": ds["images"],
        "annotations": ds["annotations"],
        "lexicon": config["paths"]["lexicons"][config["lexicon"]],
    }
    return {
        "environment": environment(),
        "modules": {
            n: bool(importlib.util.find_spec(n)) for n in ["torch", "cv2", "open_clip", "faiss", "pycocotools", "lvis"]
        },
        "resources": {k: {"path": v, "exists": Path(v).exists()} for k, v in resources.items()},
        "publication": "local development; license pending",
    }


def run(
    config: dict,
    dry_run: bool = False,
    stage: str = "all",
    resume: str | None = None,
    from_run: str | None = None,
    image: str | None = None,
) -> Path | dict:
    if dry_run:
        return plan(config, image)
    cfg = copy.deepcopy(config)
    if cfg["runtime"]["workers"] != 1:
        raise ValueError(
            "Managed runs currently support one worker; legacy NCCL launch is documented in compatibility_notes.md"
        )
    if cfg.get("sweep"):
        raise ValueError("This ID is a sweep; use sweep, or a concrete sweep member config")
    if cfg["task"] == "mapping" and not from_run and not resume:
        raise ValueError("Mapping experiments require --from-run C1 (or a concrete compatible run directory)")
    # Fingerprint the effective environment, including defaults used by model loading.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    ds = cfg["paths"]["datasets"][cfg["dataset"]]
    images = image_manifest(image or ds["images"], None if image else ds["annotations"], cfg["runtime"]["limit"])
    if cfg["task"] != "closed":
        validate_assets(cfg["paths"]["lexicons"][cfg["lexicon"]])
    inference_key, resources = inference_identity(cfg, images)
    dataset_hash = sha256(ds["annotations"]) if not image else None
    full_key = digest(
        {
            "infer": inference_key,
            "evaluation": cfg["evaluation"],
            "dataset": dataset_hash,
            "evaluator": cfg["dataset_config"]["evaluator"],
            "image": bool(image),
        }
    )
    output_base = Path(cfg["paths"]["outputs"]).resolve()
    if resume:
        root = find_run(resume, str(output_base))
        manifest = read_json(root / "manifest.json")
        if manifest["run_fingerprint"] != full_key:
            raise ValueError("Resume denied: parameters/resources/data/environment/code changed")
    else:
        stamp = now().replace(":", "").replace("-", "").replace("+", "_").replace(".", "_")
        root = output_base / cfg["id"] / ("run_" + stamp + "_" + uuid.uuid4().hex[:8])
        root.mkdir(parents=True, exist_ok=False)
        manifest = {
            "experiment_id": cfg["id"],
            "run_fingerprint": full_key,
            "inference_fingerprint": inference_key,
            "started_at": now(),
            "finished_at": None,
            "status": "created",
            "result_kind": "current_machine_run",
            "config_evidence": cfg.get("evidence"),
            "command_argv": list(getattr(sys, "orig_argv", [sys.executable, *sys.argv])),
            "code": code_version(),
            "resources": resources,
            "stages": {},
            "artifacts": {},
            "output_dir": str(root),
            "image_count": len(images),
        }
        write_json(root / "manifest.json", manifest)
    # All library-generated settings remain in the new run directory.
    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / "library_settings"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import yaml

    requested = ["infer"] if image else ["infer", "align", "evaluate"] if stage == "all" else [stage]
    with (
        RunLock(root),
        open(root / "run.log", "a", encoding="utf-8") as logfile,
        contextlib.redirect_stdout(Tee(sys.stdout, logfile)),
        contextlib.redirect_stderr(Tee(sys.stderr, logfile)),
    ):
        if resume:
            manifest = read_json(root / "manifest.json")
            if manifest["run_fingerprint"] != full_key:
                raise ValueError("Resume denied: run changed before lock acquisition")
        (root / "config_resolved.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        write_json(root / "images.json", images)
        if not image:
            write_json(
                root / "evaluation_gt.json",
                subset_annotations(read_json(ds["annotations"]), {x["image_id"] for x in images}),
            )
        try:
            manifest["status"] = "running"
            write_json(root / "manifest.json", manifest)
            if from_run:
                source = find_run(from_run, str(output_base))
                old = read_json(source / "manifest.json")
                if old["inference_fingerprint"] != inference_key:
                    raise ValueError("Prediction reuse denied: inference fingerprint differs")
                for name in ["open_words.json", "efficiency.json"]:
                    verify_artifact(source, old, name)
                    write_json(root / name, read_json(source / name))
                    manifest["artifacts"][name] = sha256(root / name)
                manifest["stages"]["infer"] = "complete"
                manifest["reused_from"] = str(source)
            for part in requested:
                print(f"[{cfg['id']}] stage={part} run={root.name}")
                if manifest["stages"].get(part) == "complete":
                    for name in {
                        "infer": ["open_words.json", "efficiency.json"],
                        "align": ["pred_aligned.json", "align_stats.json"],
                        "evaluate": ["metrics.json"],
                    }[part]:
                        verify_artifact(root, manifest, name)
                    continue
                if part == "infer":
                    _infer(cfg, root, images, manifest, inference_key)
                    artifacts = ["open_words.json", "efficiency.json"]
                elif part == "align":
                    verify_artifact(root, manifest, "open_words.json")
                    _align(cfg, root)
                    artifacts = ["pred_aligned.json", "align_stats.json"]
                elif part == "evaluate":
                    verify_artifact(root, manifest, "pred_aligned.json")
                    from promptfree_ovd.evaluation.reporting import evaluate

                    evaluate(root, cfg)
                    artifacts = ["metrics.json", "summary.csv", "bins.csv", "curve.csv", "class.csv", "report.txt"]
                else:
                    raise ValueError(f"Unknown stage {part}")
                for name in artifacts:
                    manifest["artifacts"][name] = sha256(root / name)
                manifest["stages"][part] = "complete"
                write_json(root / "manifest.json", manifest)
            manifest["status"] = (
                "complete"
                if image or all(manifest["stages"].get(x) == "complete" for x in ["infer", "align", "evaluate"])
                else "partial"
            )
            manifest["finished_at"] = now()
            write_json(root / "manifest.json", manifest)
        except BaseException as exc:
            manifest["status"] = "failed"
            manifest["finished_at"] = now()
            manifest["error"] = str(exc)
            traceback.print_exc()
            write_json(root / "manifest.json", manifest)
            raise
    return root


def _infer(config: dict, root: Path, images: list[dict], manifest: dict, key: str) -> None:
    from promptfree_ovd.pipeline import DetectionPipeline

    checkpoint = root / "checkpoint.json"
    if checkpoint.exists() and manifest.get("checkpoint_sha256") != sha256(checkpoint):
        raise ValueError("Checkpoint contents changed or incomplete commit; start a fresh run")
    saved = read_json(checkpoint) if checkpoint.exists() else {"fingerprint": key, "completed": {}, "profiles": {}}
    if saved["fingerprint"] != key:
        raise ValueError("Checkpoint fingerprint mismatch")
    pipeline = DetectionPipeline(config)
    try:
        for i, item in enumerate(images):
            iid = str(item["image_id"])
            if iid in saved["completed"]:
                continue
            records, profile = pipeline.predict(item["path"], item["image_id"])
            validate_predictions(records, config["task"] == "closed")
            saved["completed"][iid] = records
            saved["profiles"][iid] = profile
            write_json(checkpoint, saved)
            manifest["checkpoint_sha256"] = sha256(checkpoint)
            write_json(root / "manifest.json", manifest)
            print(f"  image {i + 1}/{len(images)}: {len(records)} detections")
    finally:
        del pipeline
        import gc

        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    all_records = [p for item in images for p in saved["completed"][str(item["image_id"])]]
    write_json(root / "open_words.json", all_records)
    profiles = [saved["profiles"][str(item["image_id"])] for item in images]
    warmup = config["inference"]["profile_warmup"]
    write_json(
        root / "efficiency.json",
        {
            "n_images": len(images),
            "n_written": len(all_records),
            "sum_total_seconds": sum(p["seconds"] for p in profiles),
            "latency_samples_ms": [p["seconds"] * 1000 for p in profiles[warmup:]],
            "profile_warmup": warmup,
            "profiles": profiles,
            "notes": "Includes zero-detection images; timing schema differs from legacy success-only counters",
        },
    )


def _align(config: dict, root: Path) -> None:
    predictions = read_predictions(root / "open_words.json", config["task"] == "closed")
    if config["task"] == "closed":
        aligned = predictions
        stats = {"mode": "closed_set", "mapping": "bypassed"}
    else:
        categories = read_json(root / "evaluation_gt.json")["categories"]
        if config["dataset_config"]["evaluator"] == "lvis":
            from promptfree_ovd.evaluation.lvis_alignment import align_predictions
        else:
            from promptfree_ovd.evaluation.coco_alignment import align_predictions
        aligned, stats = align_predictions(predictions, categories, config)
    write_json(root / "pred_aligned.json", aligned)
    write_json(root / "align_stats.json", stats)
    alias = "pred_aligned_lvis.json" if config["dataset_config"]["evaluator"] == "lvis" else "pred_aligned_coco80.json"
    write_json(root / alias, aligned)
