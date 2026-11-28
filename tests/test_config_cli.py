import json
import pytest
from promptfree_ovd.config import resolve, read_yaml, merge
from promptfree_ovd.experiments.registry import list_experiments
from promptfree_ovd.experiments.sweep import expand_sweep
from promptfree_ovd.cli import main


def test_registry_resolves_every_experiment():
    entries = list_experiments()
    assert len(entries) >= 47
    assert {"B0", "B1", "B2", "B3", "B4", "B5", "C1", "C0", "A12", "A13", "M0", "M1", "M2", "M3"} <= {
        e["id"] for e in entries
    }
    for e in entries:
        assert resolve(e["id"])["id"] == e["id"]


def test_c1_and_inheritance():
    c = resolve("C1")
    a = resolve("A3")
    assert c["inference"]["faiss_topk"] == 1024
    assert c["inference"]["topk_min"] == c["inference"]["topk_max"] == 300
    assert c["inference"]["gate_mode"] == "hybrid"
    assert a["inference"] == {**c["inference"], "gate_mode": "margin80"}
    assert resolve("A9")["alias_of"] == "C1"
    assert resolve("A11c")["alias_of"] == "C1"
    assert resolve("M3")["lexicon"] == "coco80"
    assert resolve("XD_lvis_adapted_C1")["lexicon"] == "lvis"


def test_source_defaults_not_silently_c1():
    assert resolve("XD_cocoo_sketch_OPENONLY")["inference"]["faiss_topk"] == 128
    assert resolve("B0")["inference"]["neg_enable"] == 1
    assert resolve("B0")["inference"]["gate_enable"] == 0


@pytest.mark.parametrize(
    "override",
    [
        "inference.missing=1",
        "inference.t=0",
        "inference.gate_mode=invalid",
        "inference.topdets=0",
        "inference.topk_min=999",
        "evaluation.map_mode=M8",
    ],
)
def test_invalid_overrides(override):
    with pytest.raises((ValueError, TypeError)):
        resolve("C1", overrides=[override])


def test_cycle(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml")
    (tmp_path / "b.yaml").write_text("extends: a.yaml")
    with pytest.raises(ValueError, match="cycle"):
        read_yaml(tmp_path / "a.yaml")


def test_merge_does_not_mutate():
    b = {"x": {"y": 1}}
    assert merge(b, {"x": {"z": 2}}) == {"x": {"y": 1, "z": 2}}
    assert b == {"x": {"y": 1}}


def test_sweeps():
    assert [c["inference"]["topdets"] for c in expand_sweep(resolve("A12"))] == [10, 20, 50, 100, 200]
    assert len(expand_sweep(resolve("A13"))) == 3


def test_cli_dry_run(capsys):
    assert main(["run", "C1", "--dry-run"]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["executes_gpu"] is False
    assert p["config"]["inference"]["gate_mode"] == "hybrid"


def test_single_image_plan_no_gt(capsys):
    assert main(["predict", "--image", "arbitrary.jpg", "--config", "C1", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["annotations"] is None


@pytest.mark.parametrize("dataset", ["lvis", "cocoo_sketch", "coco"])
def test_dataset_override_updates_evaluator(dataset):
    overridden = resolve("C1", overrides=[f"dataset={dataset}"])
    selected = resolve("C1", dataset=dataset)
    assert overridden["dataset_config"] == selected["dataset_config"]
    assert overridden["dataset"] == selected["dataset"]


def test_bundled_lexicon_from_other_working_directory(tmp_path, monkeypatch):
    from pathlib import Path
    from promptfree_ovd.config import config_root
    from promptfree_ovd.retrieval.lexical_index import sha256

    expected = config_root().parent / "assets/lexicons/default"
    monkeypatch.chdir(tmp_path)
    cfg = resolve("C1")
    assert Path(cfg["paths"]["lexicons"]["default"]) == expected
    manifest = json.loads((expected / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        assert sha256(expected / name) == digest
    local = tmp_path / "paths.yaml"
    local.write_text("lexicons:\n  default: custom-words\n")
    assert resolve("C1", paths=str(local))["paths"]["lexicons"]["default"] == "custom-words"
    assert resolve("C1", overrides=["paths.lexicons.default=other-words"])["paths"]["lexicons"]["default"] == "other-words"


def test_bundled_lexicon_uses_installed_resource_root(tmp_path, monkeypatch):
    import shutil
    import promptfree_ovd.config as configuration

    installed = tmp_path / "share/promptfree-ovd"
    shutil.copytree(configuration.config_root(), installed / "configs")
    monkeypatch.setattr(configuration, "config_root", lambda: installed / "configs")
    assert configuration.resolve("C1")["paths"]["lexicons"]["default"] == str(installed / "assets/lexicons/default")
