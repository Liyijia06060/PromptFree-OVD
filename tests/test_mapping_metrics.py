import json
import numpy as np
import pytest
from promptfree_ovd.config import resolve
from promptfree_ovd.evaluation.coco_alignment import lexical_lookup, align_predictions
from promptfree_ovd.evaluation.lvis_alignment import align_predictions as align_lvis
from promptfree_ovd.evaluation.legacy_metrics import _compute_pred_records
from promptfree_ovd.gating.coco_prototypes import COCO80_IDS, COCO80_NAMES

CATS = [{"id": 63, "name": "couch"}, {"id": 62, "name": "chair"}]


def test_real_coco_ids():
    assert len(COCO80_IDS) == len(COCO80_NAMES) == 80
    assert COCO80_IDS[COCO80_NAMES.index("couch")] == 63
    assert COCO80_IDS[-1] == 90


@pytest.mark.parametrize(
    "mode,policy,expected",
    [("M0", "legacy", 63), ("M0", "standard", None), ("M1", "standard", 63), ("M2", "standard", 63)],
)
def test_alias_modes(mode, policy, expected):
    assert lexical_lookup(["sofa"], CATS, mode, policy)["sofa"][0] == expected


def test_fuzzy_only_legacy():
    cats = [{"id": 1, "name": "refrigerator"}]
    assert lexical_lookup(["refrigerato"], cats, "M1", "legacy")["refrigerato"][0] == 1
    assert lexical_lookup(["refrigerato"], cats, "M1", "standard")["refrigerato"][0] is None


def test_m2_semantic_projection_preserves_fields():
    cfg = resolve("M2")
    cfg["evaluation"]["mapping_policy"] = "standard"
    pred = [{"image_id": 1, "bbox": [0, 0, 3, 4], "score": 0.5, "label": "lounger", "objectness": 0.7, "label_id": 900}]

    def encode(words):
        return np.array([[1.0, 0.0] if w in ["couch", "lounger"] else [0.0, 1.0] for w in words])

    out, stats = align_predictions(pred, CATS, cfg, encode)
    assert out[0]["category_id"] == 63 and out[0]["label_id"] == 900 and out[0]["align_src"] == "clip"


def test_lvis_synonyms_and_noncontiguous_ids():
    cfg = resolve("XD_lvis_C1")
    cfg["evaluation"]["map_mode"] = "M1"
    cats = [{"id": 70, "name": "cellular_telephone", "synonyms": ["mobile phone", "cellular_telephone"]}]
    pred = [{"image_id": 1, "bbox": [0, 0, 3, 4], "score": 0.5, "label": "mobile phone"}]
    out, _ = align_lvis(pred, cats, cfg)
    assert out[0]["category_id"] == 70


def test_tp_mc_hal_and_zero_detection_images():
    preds = [
        {"image_id": 1, "category_id": cat, "bbox": box, "score": 0.5}
        for cat, box in [(1, [0, 0, 10, 10]), (2, [0, 0, 10, 10]), (1, [20, 20, 3, 3])]
    ]
    records, h, _ = _compute_pred_records(preds, {1: [([0, 0, 10, 10], 1)]}, {1: "cat", 2: "dog"}, 2, 0.5, "score")
    assert [r["outcome"] for r in records] == ["TP", "MC", "HAL"]
    assert h["HOR"] == pytest.approx(1 / 3) and h["FPPI"] == 0.5 and h["n_img"] == 2
    _, duplicate, _ = _compute_pred_records(
        [preds[0], preds[0]], {1: [([0, 0, 10, 10], 1)]}, {1: "cat"}, 1, 0.5, "score"
    )
    assert duplicate["TP"] == 2  # diagnostic definition, not AP matching


def tiny_gt(lvis=False):
    image = {"id": 1, "width": 20, "height": 20, "file_name": "1.jpg"}
    if lvis:
        image.update(neg_category_ids=[], not_exhaustive_category_ids=[])
    cats = [
        {"id": 1, "name": "cat", "frequency": "r", "synonyms": ["cat"]},
        {"id": 2, "name": "dog", "frequency": "c", "synonyms": ["dog"]},
        {"id": 3, "name": "bird", "frequency": "f", "synonyms": ["bird"]},
    ]
    return {
        "info": {},
        "images": [image],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 10, 10],
                "area": 100,
                "iscrowd": 0,
                "segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]],
            }
        ],
        "categories": cats,
    }


def test_official_coco_perfect_and_empty(tmp_path):
    pytest.importorskip("pycocotools")
    from promptfree_ovd.evaluation.coco_metrics import evaluate_coco

    p = tmp_path / "gt.json"
    p.write_text(json.dumps(tiny_gt()))
    assert evaluate_coco(str(p), [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.99}])[
        "AP"
    ] == pytest.approx(1)
    assert evaluate_coco(str(p), [])["AP"] == 0


def test_official_lvis_frequency_metrics(tmp_path):
    pytest.importorskip("lvis")
    from promptfree_ovd.evaluation.lvis_metrics import evaluate_lvis

    p = tmp_path / "gt.json"
    p.write_text(json.dumps(tiny_gt(True)))
    scores = evaluate_lvis(str(p), [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.99}])
    assert scores["APr"] == pytest.approx(1) and {"APc", "APf"} <= scores.keys()
    assert evaluate_lvis(str(p), [])["AP"] == 0
