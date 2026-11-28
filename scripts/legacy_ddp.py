"""Legacy NCCL entry point. Multi-GPU execution is preserved but unverified here."""

import argparse, json, os, runpy, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from promptfree_ovd.config import resolve

p = argparse.ArgumentParser()
p.add_argument("--config", default="C1")
p.add_argument("--paths")
p.add_argument("--output", required=True)
a = p.parse_args()
cfg = resolve(a.config, a.paths)
if cfg["task"] != "open":
    raise ValueError("Legacy launcher handles open inference only")
out = Path(a.output).resolve()
if (out / "open_words.json").exists():
    raise FileExistsError("Use a fresh output directory")
out.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(out / "library_settings"))
os.environ["ULTRALYTICS_ROOT"] = cfg["paths"]["ultralytics_root"]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import open_clip

factory = open_clip.create_model_and_transforms


def local_factory(*args, **kw):
    kw["pretrained"] = cfg["paths"]["clip_checkpoint"]
    kw["force_quick_gelu"] = True
    return factory(*args, **kw)


open_clip.create_model_and_transforms = local_factory
ds = cfg["paths"]["datasets"][cfg["dataset"]]
argv = [
    "yuan10.py",
    "--images",
    ds["images"],
    "--coco_ann",
    ds["annotations"],
    "--yolo",
    cfg["paths"]["weights"][cfg["backbone"]],
    "--faiss_dir",
    cfg["paths"]["lexicons"][cfg["lexicon"]],
    "--out",
    str(out),
    "--open_pred_json",
    str(out / "open_words.json"),
    "--eff_json",
    str(out / "efficiency.json"),
    "--resume",
    "0",
]
for k, v in cfg["inference"].items():
    argv.extend(["--" + k, str(v)])
if int(os.environ.get("RANK", "0")) == 0:
    (out / "legacy_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
sys.argv = argv
runpy.run_path(str(root / "legacy/yuan10.py"), run_name="__main__")
