import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from promptfree_ovd.cli import main
from promptfree_ovd.config import resolve
from promptfree_ovd.evaluation.datasets import image_manifest
from promptfree_ovd.utils.io import write_json


def test_missing_explicit_paths_is_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Explicit resource"):
        resolve("C1", paths=str(tmp_path / "missing.yaml"))


def test_batch_predict_is_inference_only(tmp_path, capsys):
    (tmp_path / "nested").mkdir()
    for name in ["alpha.jpg", "nested/beta.png"]:
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    records = image_manifest(str(tmp_path))
    assert [x["image_id"] for x in records] == [0, 1]
    assert main(["predict", "--images", str(tmp_path), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["annotations"] is None
    assert plan["pipeline"] == ["infer"]


def test_visualization_uses_recorded_image_and_boxes(tmp_path, capsys):
    image = tmp_path / "input.png"
    Image.new("RGB", (40, 40), "black").save(image)
    write_json(tmp_path / "images.json", [{"image_id": 4, "path": str(image)}])
    write_json(
        tmp_path / "open_words.json", [{"image_id": 4, "bbox": [3, 18, 10, 10], "label": "example", "score": 0.4}]
    )
    output = tmp_path / "render.png"
    assert main(["visualize", "--run", str(tmp_path), "--image-id", "4", "--output", str(output)]) == 0
    with Image.open(output) as rendered:
        assert rendered.size == (40, 40)
        assert rendered.getpixel((3, 20)) == (20, 184, 166)
    assert main(["visualize", "--run", str(tmp_path), "--image-id", "99", "--output", str(output)]) == 2
    assert "absent" in capsys.readouterr().err


def test_proposals_do_not_require_clip_or_annotations(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from promptfree_ovd.models import yolo_proposals as adapter

    image = tmp_path / "frame.png"
    Image.new("RGB", (30, 30)).save(image)
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"fixture")
    cfg = resolve("C1", overrides=["inference.device=cpu"])
    cfg["paths"]["weights"]["yolov10n"] = str(weights)
    cfg["paths"]["clip_checkpoint"] = "missing-clip"
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "settings"))
    monkeypatch.setattr(adapter, "load_yolo", lambda *a: object())
    monkeypatch.setattr(
        adapter,
        "get_proposals",
        lambda *a: (np.array([[2, 3, 12, 23]], dtype=np.float32), np.array([0.7]), np.array([5])),
    )
    out = adapter.export_proposals(cfg, str(image), str(tmp_path / "proposals.json"))
    result = json.loads(out.read_text())
    assert result["kind"] == "raw_yolo_proposals"
    assert result["proposals"][0]["bbox"] == [2.0, 3.0, 10.0, 20.0]
    assert result["proposals"][0]["detector_class_id"] == 5
    with pytest.raises(FileExistsError):
        adapter.export_proposals(cfg, str(image), str(out))


def test_empty_vocabulary_rejected(tmp_path):
    from promptfree_ovd.retrieval.lexical_index import validate_assets

    (tmp_path / "vocab.txt").write_text("")
    np.save(tmp_path / "T.npy", np.empty((0, 768), dtype=np.float32))
    (tmp_path / "index.faiss").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="at least one"):
        validate_assets(tmp_path, check_index=False)
