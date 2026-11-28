"""Check local documentation and every registered CLI plan without running models."""

from __future__ import annotations

import hashlib
import argparse
import contextlib
import io
import json
import re
import shlex
from pathlib import Path
from urllib.parse import unquote, urlsplit

from promptfree_ovd.cli import main, parser
from promptfree_ovd.config import resolve
from promptfree_ovd.experiments.registry import list_experiments


def check(root: Path) -> dict:
    failures = []
    for name, record in json.loads((root / "legacy/SHA256.json").read_text()).items():
        if hashlib.sha256((root / "legacy" / name).read_bytes()).hexdigest() != record["sha256"]:
            failures.append(f"Legacy SHA256 mismatch: {name}")
    plans = []
    for entry in list_experiments():
        name = entry["id"]
        cfg = resolve(name)
        command = "sweep" if cfg.get("sweep") else "run"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main([command, name, "--dry-run"])
        if status:
            failures.append(f"{name}: CLI exit {status}")
            continue
        data = json.loads(output.getvalue())
        plans.append({"experiment": name, "plans": len(data) if isinstance(data, list) else 1})

    history = json.loads((root / "docs/historical_commands.json").read_text(encoding="utf-8"))
    historical = []
    for name in ["B0", "B1", "B2", "B3", "B4", "B5", "C1"]:
        cfg = resolve(name)
        record = next(h for h in history if h["paragraph"] == cfg["evidence"]["paragraph"])
        mismatches = {
            k: [v, cfg["inference"].get(k)]
            for k, v in record["flags"].items()
            if k in cfg["inference"] and v != cfg["inference"][k]
        }
        if mismatches:
            failures.append(f"{name}: historical flags differ: {mismatches}")
        historical.append({"experiment": name, "explicit_flags": len(record["flags"]), "mismatches": mismatches})

    baseline = resolve("C1")["inference"]
    ablations = {}
    expected = {
        "A1": {"coco80_syn": 0},
        "A2": {"ram_enable": 0},
        "A3": {"gate_mode": "margin80"},
        "A4": {"gate_mode": "open"},
        "A5": {"yolo_cls_weight": 0.0},
        "A6": {"yolo_cls_weight": 0.05},
        "A7": {"yolo_cls_weight": 0.15},
        "A8": {"t": 0.01},
        "A9": {},
        "A10": {"t": 0.04},
        "A11a": {"score_mode": "clip"},
        "A11b": {"score_mode": "obj"},
        "A11c": {},
    }
    for name, target in expected.items():
        diff = {k: v for k, v in resolve(name)["inference"].items() if baseline[k] != v}
        ablations[name] = diff
        if diff != target:
            failures.append(f"{name}: unexpected ablation changes {diff}")

    documents = list(root.glob("README*.md")) + [
        p for folder in ("docs", "assets", "weights") for p in (root / folder).rglob("*.md")
    ]
    link_count = command_count = 0
    for document in documents:
        content = document.read_text(encoding="utf-8-sig")
        # Inspect inline Markdown links outside fenced examples.
        prose = re.sub(r"```.*?```", "", content, flags=re.S)
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", prose):
            target = target.strip("<>")
            url = urlsplit(target)
            if url.scheme or target.startswith("//"):
                continue
            link_count += 1
            file = document.parent / unquote(url.path) if url.path else document
            if not file.exists():
                failures.append(f"{document.name}: missing link {target}")
                continue
            # Compare each spelling to directory entries, even on Windows.
            if url.path:
                current = document.parent
                for part in Path(unquote(url.path)).parts:
                    if part == "..":
                        current = current.parent
                    elif part != ".":
                        if part not in {p.name for p in current.iterdir()}:
                            failures.append(f"{document.name}: link case mismatch {target}")
                            break
                        current /= part
            if url.fragment and file.suffix == ".md":
                headings = re.findall(r"^#{1,6}\s+(.+)$", file.read_text(encoding="utf-8-sig"), re.M)
                slugs = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
                if unquote(url.fragment) not in slugs:
                    failures.append(f"{document.name}: missing anchor {target}")
        if document.name.startswith("README"):
            for block in re.findall(r"```(?:console|powershell)\n(.*?)```", content, re.S):
                for line in block.splitlines():
                    prefix = "python -m promptfree_ovd.cli "
                    if line.startswith(prefix):
                        command_count += 1
                        try:
                            with contextlib.redirect_stdout(io.StringIO()):
                                parser().parse_args(shlex.split(line[len(prefix) :]))
                        except SystemExit as exc:
                            if exc.code == 0:
                                continue
                            failures.append(f"{document.name}: invalid command {line}")
    return {
        "registered_experiments": len(plans),
        "dry_run_plans": plans,
        "historical_flags": historical,
        "ablations": ablations,
        "local_links_checked": link_count,
        "readme_cli_commands_parsed": command_count,
        "failures": failures,
    }


def cli() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = check(Path(__file__).resolve().parents[1])
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return bool(result["failures"])


if __name__ == "__main__":
    raise SystemExit(cli())
