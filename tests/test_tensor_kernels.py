import ast
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
from promptfree_ovd.config import InferenceConfig
from promptfree_ovd.features.preprocessing import _expand_xyxy, _crop_resize_cv2_rgb
from promptfree_ovd.gating.hallucination_gate import apply_gate
from promptfree_ovd.retrieval.region_naming import match_regions


def evidence():
    return {
        "top1v": torch.tensor([2.0, 2.0, 2.0]),
        "top1i": torch.tensor([0, 0, 0]),
        "p1": torch.tensor([0.5, 0.5, 0.5]),
        "comp": torch.tensor([1.0, 1.0, 1.0]),
        "margin_open_logit": torch.tensor([0.1, 0.0, 0.1]),
        "p80": torch.tensor([0.9, 0.9, 0.9]),
        "margin80": torch.tensor([0.1, 0.1, 0.0]),
        "best80_idx": torch.tensor([0, 0, 0]),
        "max_neg": None,
        "neg_margin_logit": None,
    }


@pytest.mark.parametrize(
    "mode,expected",
    [("open", [True, False, True]), ("margin80", [True, True, False]), ("hybrid", [True, False, False])],
)
def test_gate_truth_table(mode, expected):
    args = replace(InferenceConfig(), gate_mode=mode, gsize_enable=0, yolo_cls_weight=0)
    keep, _, _ = apply_gate(
        evidence(),
        np.array([[0, 0, 10, 10]] * 3),
        np.array([0.5] * 3),
        np.array([0] * 3),
        None,
        args,
        torch.device("cpu"),
        torch.ones((3, 4)),
        100,
        100,
    )
    assert keep.tolist() == expected


def test_negative_filter_even_when_gate_off():
    args = replace(InferenceConfig(), gate_enable=0, neg_enable=1, neg_delta=0.12)
    e = evidence()
    e["neg_margin_logit"] = torch.tensor([0.11, 0.12, 0.13])
    keep, _, _ = apply_gate(
        e,
        np.array([[0, 0, 10, 10]] * 3),
        np.array([0.5] * 3),
        np.array([0] * 3),
        None,
        args,
        torch.device("cpu"),
        torch.ones((3, 4)),
        100,
        100,
    )
    assert keep.tolist() == [False, True, True]


def test_legacy_roi_numerical_equivalence():
    source = (Path(__file__).resolve().parents[1] / "legacy/yuan10.py").read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    nodes = [n for n in tree.body if getattr(n, "name", None) in ["_expand_xyxy", "_crop_resize_cv2_rgb"]]
    ns = {"np": np, "cv2": cv2}
    exec(compile(ast.Module(nodes, type_ignores=[]), "legacy_roi", "exec"), ns)
    bgr = np.random.default_rng(5).integers(0, 255, (17, 23, 3), dtype=np.uint8)
    for b in [(-2, -5, 8, 9), (21, 15, 40, 40), (2, 2, 2, 2)]:
        assert _expand_xyxy(*b, 0.08, 23, 17) == ns["_expand_xyxy"](*b, 0.08, 23, 17)
        np.testing.assert_array_equal(_crop_resize_cv2_rgb(bgr, *b, 16), ns["_crop_resize_cv2_rgb"](bgr, *b, 16))


def test_semantic_suppression_and_infinite_margin():
    r = torch.tensor([[1.0, 0.0]])
    t = torch.tensor([[1.0, 0.0], [0.99, 0.01]])
    t = t / t.norm(dim=-1, keepdim=True)
    e = match_regions(r, t, torch.eye(2), None, torch.zeros(2), torch.zeros(2), InferenceConfig(), 0.02, False)
    assert torch.isinf(e["margin_open_logit"]).all()
