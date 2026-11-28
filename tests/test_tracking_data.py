import json
from pathlib import Path
import pytest
from promptfree_ovd.experiments.tracking import digest, RunLock, verify_artifact
from promptfree_ovd.retrieval.lexical_index import sha256
from promptfree_ovd.evaluation.datasets import image_manifest, subset_annotations


def test_fingerprint_order_and_change():
    assert digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1})
    assert digest({"temperature": 0.02}) != digest({"temperature": 0.04})


def test_lock_and_tampered_artifact(tmp_path):
    with RunLock(tmp_path):
        with pytest.raises(RuntimeError):
            with RunLock(tmp_path):
                pass
    assert not (tmp_path / ".run.lock").exists()
    p = tmp_path / "open_words.json"
    p.write_text("[]")
    m = {"artifacts": {"open_words.json": sha256(p)}}
    verify_artifact(tmp_path, m, p.name)
    p.write_text("[{}]")
    with pytest.raises(ValueError):
        verify_artifact(tmp_path, m, p.name)


def test_gt_free_arbitrary_names_and_subset(tmp_path):
    (tmp_path / "my_photo.jpg").write_bytes(b"fixture")
    assert image_manifest(str(tmp_path))[0]["image_id"] == 0
    gt = {"images": [{"id": 0}, {"id": 1}], "annotations": [{"image_id": 0}, {"image_id": 1}], "categories": []}
    sub = subset_annotations(gt, {0})
    assert len(sub["images"]) == len(sub["annotations"]) == 1


def test_lvis_coco_url_filenames(tmp_path):
    (tmp_path / "000000000123.jpg").write_bytes(b"fixture")
    gt = tmp_path / "gt.json"
    gt.write_text(
        json.dumps({"images": [{"id": 123, "coco_url": "https://images.cocodataset.org/val2017/000000000123.jpg"}]})
    )
    assert image_manifest(str(tmp_path), str(gt))[0]["image_id"] == 123


def test_legacy_backup_checksums():
    root = Path(__file__).resolve().parents[1]
    hashes = json.loads((root / "legacy/SHA256.json").read_text())
    for name, info in hashes.items():
        assert sha256(root / "legacy" / name) == info["sha256"]
