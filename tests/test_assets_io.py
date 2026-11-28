import json
import numpy as np
import pytest
from promptfree_ovd.retrieval.lexical_index import validate_assets, sha256
from promptfree_ovd.utils.io import read_predictions, write_json
from promptfree_ovd.postprocess.nms import nms_xyxy_np


def make_assets(tmp_path, n=3):
    (tmp_path / "vocab.txt").write_text("cat\ndog\ncar\n")
    t = np.eye(n, 8, dtype=np.float32)
    np.save(tmp_path / "T.npy", t)
    (tmp_path / "index.faiss").write_bytes(b"fixture")
    return t


def test_asset_matrix_norms(tmp_path):
    make_assets(tmp_path)
    assert validate_assets(tmp_path, 8, False)["count"] == 3
    np.save(tmp_path / "T.npy", np.ones((3, 8), np.float32))
    with pytest.raises(ValueError, match="normalized"):
        validate_assets(tmp_path, 8, False)


def test_asset_shape_and_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_assets(tmp_path, 8, False)
    make_assets(tmp_path, 2)
    with pytest.raises(ValueError, match="disagree"):
        validate_assets(tmp_path, 8, False)


def test_faiss_order(tmp_path):
    faiss = pytest.importorskip("faiss")
    t = make_assets(tmp_path)
    index = faiss.IndexFlatIP(8)
    index.add(t)
    faiss.write_index(index, str(tmp_path / "index.faiss"))
    assert validate_assets(tmp_path, 8)["index_checked"]
    index.reset()
    index.add(t[::-1].copy())
    faiss.write_index(index, str(tmp_path / "index.faiss"))
    with pytest.raises(ValueError, match="order"):
        validate_assets(tmp_path, 8)


def test_nms_suppresses_overlap_not_adjacent():
    b = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], np.float32)
    assert nms_xyxy_np(b, np.array([0.9, 0.8, 0.7]), 0.5).tolist() == [0, 2]
    assert nms_xyxy_np(np.zeros((0, 4)), np.zeros(0), 0.5).size == 0


def test_json_roundtrip_and_corruption(tmp_path):
    p = tmp_path / "pred.json"
    r = [{"image_id": 1, "bbox": [0, 0, 2, 3], "label": "dog", "score": 0.4}]
    write_json(p, r)
    assert read_predictions(p) == r
    p.write_text(" [ broken")
    with pytest.raises(ValueError):
        read_predictions(p)


def test_bad_bbox(tmp_path):
    p = tmp_path / "pred.json"
    write_json(p, [{"image_id": 1, "bbox": [0, 0, -1, 3], "label": "dog", "score": 0.4}])
    with pytest.raises(ValueError):
        read_predictions(p)
