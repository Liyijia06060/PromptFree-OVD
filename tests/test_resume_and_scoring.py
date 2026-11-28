from pathlib import Path
import json
import pytest
from promptfree_ovd.config import resolve
from promptfree_ovd.experiments.tracking import inference_identity


def test_content_fingerprint_changes_on_weight_or_image_bytes(tmp_path):
    cfg = resolve("C0")
    cfg["paths"]["ultralytics_root"] = ""
    w = tmp_path / "model.pt"
    w.write_bytes(b"one")
    image = tmp_path / "image.jpg"
    image.write_bytes(b"one")
    cfg["paths"]["weights"]["yolov10n"] = str(w)
    items = [{"image_id": 3, "path": str(image)}]
    first, _ = inference_identity(cfg, items)
    w.write_bytes(b"two")
    second, _ = inference_identity(cfg, items)
    assert first != second
    image.write_bytes(b"two")
    third, _ = inference_identity(cfg, items)
    assert second != third


def test_zero_detection_checkpoint_resume_and_tamper(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from promptfree_ovd.experiments.runner import _infer
    from promptfree_ovd.utils.io import read_json
    import promptfree_ovd.pipeline as pipeline

    calls = []

    class Fake:
        def __init__(self, config):
            pass

        def predict(self, path, image_id):
            calls.append(image_id)
            return [], {"seconds": 0.1, "detections": 0}

    monkeypatch.setattr(pipeline, "DetectionPipeline", Fake)
    cfg = resolve("C0")
    manifest = {}
    images = [{"image_id": 7, "path": "unused"}]
    _infer(cfg, tmp_path, images, manifest, "key")
    _infer(cfg, tmp_path, images, manifest, "key")
    assert calls == [7]
    assert read_json(tmp_path / "efficiency.json")["n_images"] == 1
    (tmp_path / "checkpoint.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        _infer(cfg, tmp_path, images, manifest, "key")


def test_final_product_score_is_independent_of_gate_score_mode():
    torch = pytest.importorskip("torch")
    import numpy as np
    from promptfree_ovd.config import InferenceConfig
    from promptfree_ovd.postprocess.scoring import write_detections
    from dataclasses import replace

    e = {
        "top1v": torch.tensor([2.0]),
        "top1i": torch.tensor([0]),
        "p1": torch.tensor([0.5]),
        "comp": torch.tensor([1.0]),
        "margin_open_logit": torch.tensor([1.0]),
        "p80": torch.tensor([0.8]),
        "margin80": torch.tensor([0.4]),
        "best80_idx": torch.tensor([0]),
        "max_neg": None,
        "neg_margin_logit": None,
    }
    scores = []
    for mode in ["clip", "obj", "geo"]:
        rows = write_detections(
            e,
            torch.tensor([True]),
            torch.tensor([0.2]),
            torch.tensor([0.9]),
            np.array([[0, 0, 4, 5]]),
            torch.tensor([0]),
            ["custom open name"],
            3,
            replace(InferenceConfig(), score_mode=mode),
        )
        assert rows[0]["label"] == "custom open name" and rows[0]["label_id"] == 0
        scores.append(rows[0]["score"])
    assert scores == pytest.approx([0.1, 0.1, 0.1])


def test_mapping_without_source_creates_no_run(tmp_path):
    from promptfree_ovd.experiments.runner import run

    cfg = resolve("M0")
    cfg["paths"]["outputs"] = str(tmp_path / "runs")
    with pytest.raises(ValueError, match="require --from-run"):
        run(cfg)
    assert not (tmp_path / "runs").exists()


def test_effective_environment_and_locked_resume(tmp_path, monkeypatch):
    import os
    from promptfree_ovd.experiments import runner

    cfg = resolve("C0")
    cfg["paths"]["outputs"] = str(tmp_path / "runs")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "settings"))
    monkeypatch.setattr(runner, "image_manifest", lambda *args: [])

    def identity(*args):
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        return "fixed", {}

    monkeypatch.setattr(runner, "inference_identity", identity)
    monkeypatch.setattr(
        runner,
        "_infer",
        lambda cfg, root, *args: (
            (root / "open_words.json").write_text("[]"),
            (root / "efficiency.json").write_text("{}"),
        ),
    )
    root = runner.run(cfg, image="unused.jpg")
    before = {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
    (root / ".run.lock").write_text("other process")
    with pytest.raises(RuntimeError, match="locked"):
        runner.run(cfg, image="unused.jpg", resume=str(root))
    assert all((root / name).read_bytes() == data for name, data in before.items())
    (root / ".run.lock").unlink()
    assert runner.run(cfg, image="unused.jpg", resume=str(root)) == root
