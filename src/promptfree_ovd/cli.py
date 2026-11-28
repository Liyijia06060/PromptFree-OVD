"""Unified CPU-friendly experiment and inference command line."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .config import resolve


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="promptfree-ovd", description="Frozen YOLO + CLIP lexical detection")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List registered experiments")

    def common(c):
        c.add_argument("--paths", help="Local resource YAML (default configs/paths.local.yaml)")
        c.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
        c.add_argument("--dataset")
        c.add_argument("--backbone", choices=["yolov10n", "yolov10s", "yolov8n"])

    for name in ["show", "run", "sweep"]:
        c = sub.add_parser(name)
        c.add_argument("experiment")
        common(c)
        if name in ("run", "sweep"):
            c.add_argument("--dry-run", action="store_true")
        if name == "run":
            c.add_argument("--stage", choices=["all", "infer", "align", "evaluate"], default="all")
            c.add_argument("--resume", metavar="RUN_DIRECTORY")
            c.add_argument("--from-run")
    for name in ["doctor", "check-assets"]:
        c = sub.add_parser(name)
        c.add_argument("--config", default="C1")
        common(c)
        if name == "check-assets":
            c.add_argument("--all", action="store_true")
    c = sub.add_parser("predict")
    c.add_argument(
        "--image", "--images", dest="image", required=True, help="Image file or directory (recursive); no GT"
    )
    c.add_argument("--config", default="C1")
    c.add_argument("--dry-run", action="store_true")
    common(c)
    c = sub.add_parser("proposals", help="Export raw frozen YOLO candidates without CLIP or GT")
    c.add_argument("--images", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--config", default="C1")
    common(c)
    c = sub.add_parser("visualize", help="Render actual predictions from a completed run")
    c.add_argument("--run", required=True)
    c.add_argument("--image-id", type=int, required=True)
    c.add_argument("--output", required=True)
    for name in ["compare", "results"]:
        c = sub.add_parser(name)
        c.add_argument("experiments", nargs="+" if name == "compare" else 1)
        c.add_argument("--outputs", default="outputs")
        c.add_argument("--csv")
        c.add_argument("--markdown")
    c = sub.add_parser("prepare-subset")
    c.add_argument("--images", required=True)
    c.add_argument("--annotations", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--count", type=int, default=50)
    c = sub.add_parser("build-lexicon")
    c.add_argument("--vocab")
    c.add_argument("--coco80", action="store_true")
    c.add_argument("--output", required=True)
    c.add_argument("--config", default="C1")
    common(c)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "visualize":
            from .utils.visualization import render_predictions

            print(render_predictions(args.run, args.image_id, args.output))
            return 0
        if args.command == "list":
            from .experiments.registry import list_experiments

            print("\n".join(f"{e['id']:30s} {e['description']}" for e in list_experiments()))
            return 0
        if args.command in ["compare", "results"]:
            from .experiments.comparison import collect, markdown

            rows = collect(args.experiments, args.outputs)
            table = markdown(rows)
            print(table)
            if args.markdown:
                Path(args.markdown).write_text(table, encoding="utf-8")
            if args.csv:
                import csv

                fields = list(dict.fromkeys(k for r in rows for k in r))
                with open(args.csv, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    w.writerows(rows)
            return 0
        if args.command == "prepare-subset":
            from .evaluation.datasets import image_manifest, subset_annotations
            from .utils.io import read_json, write_json
            import shutil

            if args.count <= 0:
                raise ValueError("--count must be positive")
            items = image_manifest(args.images, args.annotations, args.count)
            out = Path(args.output)
            out.mkdir(parents=True, exist_ok=False)
            (out / "images").mkdir()
            for item in items:
                shutil.copy2(item["path"], out / "images" / Path(item["path"]).name)
            gt = subset_annotations(read_json(args.annotations), {i["image_id"] for i in items})
            for image in gt["images"]:
                image["file_name"] = Path(image.get("file_name", image.get("coco_url", ""))).name
            write_json(out / "annotations.json", gt)
            print(out.resolve())
            return 0
        cfg = resolve(
            getattr(args, "experiment", None) or getattr(args, "config", "C1"),
            args.paths,
            args.set,
            args.dataset,
            args.backbone,
        )
        if args.command == "proposals":
            from .models.yolo_proposals import export_proposals

            print(export_proposals(cfg, args.images, args.output))
            return 0
        if args.command == "show":
            import yaml

            print(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
            return 0
        if args.command == "doctor":
            from .experiments.runner import doctor

            print(json.dumps(doctor(cfg), indent=2, ensure_ascii=False))
            return 0
        if args.command == "check-assets":
            from .retrieval.lexical_index import validate_assets

            names = ["default", "lvis"] if args.all else [cfg["lexicon"]]
            print(json.dumps({n: validate_assets(cfg["paths"]["lexicons"][n]) for n in names}, indent=2))
            return 0
        if args.command == "build-lexicon":
            from .retrieval.build_index import build_index

            print(build_index(cfg, args.output, args.vocab, args.coco80))
            return 0
        if args.command == "sweep":
            from .experiments.sweep import execute_sweep

            result = execute_sweep(cfg, args.dry_run)
        else:
            from .experiments.runner import run

            result = run(
                cfg,
                dry_run=args.dry_run,
                stage=getattr(args, "stage", "all"),
                resume=getattr(args, "resume", None),
                from_run=getattr(args, "from_run", None),
                image=getattr(args, "image", None),
            )
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
