"""Strict configuration inheritance and historical inference parameter schema."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import copy, os, sysconfig
import yaml


@dataclass(frozen=True)
class InferenceConfig:
    device: str = "cuda:0"
    score_thr: float = 0.001
    nms_iou: float = 0.7
    min_box_wh: int = 0
    max_boxes: int = 300
    crop_expand: float = 0.016
    shrink: float = 0.0
    pre_roi_score_thr: float = 0.0
    pre_roi_topk: int = 0
    topdets: int = 100
    clip_arch: str = "ViT-L-14-336"
    clip_ckpt: str = "openai"
    t: float = 0.02
    prompt_ens: int = 1
    fp16: int = 1
    roi_bs: int = 48
    score_mode: str = "geo"
    geo_w: float = 0.5
    geo_small_boost: float = 0.0
    geo_eps: float = 1e-06
    small_fuse: str = "harm"
    coco80_syn: int = 1
    progress_every: int = 200
    pbar: int = 1
    opencv_threads: int = 0
    gate_enable: int = 1
    gamma: float = 1.25
    delta_m: float = 0.02
    sem_tau: float = 0.76
    gate_mode: str = "open"
    gate_score_thr: float = 0.05
    gate_margin_thr: float = 0.05
    gsize_enable: int = 0
    gsize_mode: str = "ratio"
    gsize_thr: float = 0.02
    gsize_coco_scale: float = 1.0
    gsize_gamma: float = 1.1
    gsize_delta: float = -0.02
    gate_score_thr_s: float = -1.0
    gate_margin_thr_s: float = -1.0
    delta_m_s: float = -1.0
    yolo_cls_weight: float = 0.1
    faiss_enable: int = 1
    faiss_use_gpu: int = 1
    faiss_topk: int = 128
    ram_enable: int = 1
    ram_topm: int = 24
    ram_alpha: float = 0.08
    ram_beta: float = 0.04
    auto_topk: int = 1
    topk_min: int = 16
    topk_max: int = 64
    topk: int = 32
    roi_sharpen: int = 0
    tiny_area_ratio: float = 0.0
    tiny_expand: float = 0.35
    tiny_feat_alpha: float = 0.5
    profile: int = 1
    profile_warmup: int = 5
    obj_thr: float = 0.01
    out_score_thr: float = 0.0015
    post_nms: int = 1
    post_nms_iou: float = 0.6
    neg_enable: int = 1
    neg_delta: float = 0.12
    neg_words: str = ""

    def validate(self) -> None:
        for key in ("t", "roi_bs", "max_boxes", "topdets", "topk", "topk_min", "topk_max", "faiss_topk"):
            if getattr(self, key) <= 0:
                raise ValueError(f"inference.{key} must be positive")
        if self.topk_min > self.topk_max:
            raise ValueError("topk_min must not exceed topk_max")
        for key, choices in {
            "gate_mode": ("open", "margin80", "hybrid"),
            "score_mode": ("geo", "clip", "obj"),
            "gsize_mode": ("coco", "ratio"),
            "small_fuse": ("same", "harm", "min"),
        }.items():
            if getattr(self, key) not in choices:
                raise ValueError(f"Invalid {key}")
        for key in (
            "nms_iou",
            "post_nms_iou",
            "score_thr",
            "obj_thr",
            "out_score_thr",
            "tiny_area_ratio",
            "tiny_feat_alpha",
            "geo_w",
            "yolo_cls_weight",
        ):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"inference.{key} must be in [0,1]")
        for key in (
            "gate_enable",
            "gsize_enable",
            "faiss_enable",
            "ram_enable",
            "coco80_syn",
            "neg_enable",
            "post_nms",
            "auto_topk",
            "roi_sharpen",
            "fp16",
        ):
            if getattr(self, key) not in (0, 1):
                raise ValueError(f"inference.{key} must be 0 or 1")


def config_root() -> Path:
    source = Path(__file__).resolve().parents[2] / "configs"
    if source.is_dir():
        return source
    repo = Path(__file__).resolve().parents[2].parent / "configs"
    if (repo / "experiments").is_dir():
        return repo
    return Path(sysconfig.get_path("data")) / "share/promptfree-ovd/configs"


def merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def read_yaml(path: Path, stack: tuple = ()) -> dict:
    path = path.resolve()
    if path in stack:
        raise ValueError(f"Configuration inheritance cycle: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    parents = data.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    result = {}
    for parent in parents:
        result = merge(result, read_yaml(path.parent / parent, stack + (path,)))
    return merge(result, data)


def resolve(
    experiment: str,
    paths: str | None = None,
    overrides: list[str] | None = None,
    dataset: str | None = None,
    backbone: str | None = None,
) -> dict:
    root = config_root()
    candidate = Path(experiment)
    file = candidate if candidate.is_file() else root / "experiments" / f"{experiment}.yaml"
    data = read_yaml(file)
    if dataset:
        data["dataset"] = dataset
    if backbone:
        data["backbone"] = backbone
    profile = read_yaml(root / "datasets" / f"{data['dataset']}.yaml")
    data["dataset_config"] = profile
    resources = read_yaml(root / "paths.example.yaml")
    local = Path(paths) if paths else Path.cwd() / "configs/paths.local.yaml"
    if paths and not local.is_file():
        raise FileNotFoundError(f"Explicit resource configuration does not exist: {local}")
    if local.is_file():
        resources = merge(resources, read_yaml(local))
    data["paths"] = resources
    for assignment in overrides or []:
        if "=" not in assignment:
            raise ValueError("Overrides require section.key=value")
        name, value = assignment.split("=", 1)
        keys = name.split(".")
        target = data
        for k in keys[:-1]:
            if k not in target or not isinstance(target[k], dict):
                raise ValueError(f"Unknown override: {name}")
            target = target[k]
        if keys[-1] not in target:
            raise ValueError(f"Unknown override: {name}")
        target[keys[-1]] = yaml.safe_load(value)
        if name == "dataset":
            data["dataset_config"] = read_yaml(root / "datasets" / f"{data['dataset']}.yaml")
    unknown = set(data) - {
        "id",
        "description",
        "evidence",
        "dataset",
        "dataset_config",
        "backbone",
        "lexicon",
        "task",
        "inference",
        "evaluation",
        "runtime",
        "paths",
        "sweep",
        "alias_of",
    }
    if unknown:
        raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")
    infer = InferenceConfig(**data["inference"])
    infer.validate()
    data["inference"] = asdict(infer)
    if data["evaluation"]["map_mode"] not in ("M0", "M1", "M2"):
        raise ValueError("Invalid mapping mode")
    if data["evaluation"]["mapping_policy"] not in ("legacy", "standard"):
        raise ValueError("Invalid mapping policy")
    if data["lexicon"] not in ("default", "lvis", "coco80"):
        raise ValueError("Unknown lexicon")
    if data["runtime"]["limit"] < 0:
        raise ValueError("limit must be nonnegative")
    for section, allowed in {
        "evaluation": {
            "map_mode",
            "mapping_policy",
            "iou_thr",
            "clip_sim_thr",
            "clip_batch",
            "fuzzy_enable",
            "fuzzy_cutoff",
            "bins",
            "bins_field",
            "curve_n",
            "curve_field",
            "topk_cat",
            "ignore_crowd",
            "lvis_sim_thr",
            "lvis_max_dets",
        },
        "runtime": {"seed", "deterministic", "cudnn_benchmark", "limit", "workers"},
        "dataset_config": {"name", "evaluator", "description"},
    }.items():
        if set(data[section]) - allowed:
            raise ValueError(f"Unknown {section} keys: {set(data[section]) - allowed}")
    for key in ("clip_batch", "bins", "curve_n", "topk_cat", "lvis_max_dets"):
        if data["evaluation"][key] <= 0:
            raise ValueError(f"evaluation.{key} must be positive")
    if not 0 < data["evaluation"]["iou_thr"] <= 1:
        raise ValueError("evaluation.iou_thr must be in (0,1]")
    if data["runtime"]["deterministic"] and data["runtime"]["cudnn_benchmark"]:
        raise ValueError("Disable cudnn_benchmark when requesting deterministic algorithms")

    # Normalize paths relative to caller working directory, never relative to original research tree.
    def expand(x):
        if isinstance(x, dict):
            return {k: expand(v) for k, v in x.items()}
        return os.path.expandvars(os.path.expanduser(x)) if isinstance(x, str) else x

    data["paths"] = expand(data["paths"])
    # The shipped default follows the source/wheel resources, not the caller directory.
    if data["paths"]["lexicons"]["default"] == "assets/lexicons/default":
        data["paths"]["lexicons"]["default"] = str(root.parent / "assets/lexicons/default")
    return data
