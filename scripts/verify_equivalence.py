"""Compare original per-image arithmetic with modular pipeline using identical YOLO proposals."""

from pathlib import Path
import os, sys, ast, textwrap, json, argparse
import numpy as np
import torch, cv2, open_clip

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["YOLO_CONFIG_DIR"] = str(R / "outputs/library_settings")
from promptfree_ovd.config import resolve
from promptfree_ovd.pipeline import DetectionPipeline
from promptfree_ovd.utils.io import write_json
import promptfree_ovd.models.yolo_proposals as adapter

source = (R / "legacy/yuan10.py").read_text(encoding="utf-8-sig")
tree = ast.parse(source)
keep = {
    "_crop_resize_cv2_rgb",
    "_preprocess_full_cv2_rgb",
    "_expand_xyxy",
    "_to_tensor_and_normalize",
    "nms_xyxy_np",
    "_size_bucket",
    "_now",
    "_sync",
}
nodes = [
    n
    for n in tree.body
    if getattr(n, "name", None) in keep
    or isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "COCO80_NAMES" for t in n.targets)
]
ns = {"torch": torch, "np": np, "cv2": cv2, "time": __import__("time"), "is_rank0": lambda: True}
exec(compile(ast.Module(nodes, type_ignores=[]), "original_functions", "exec"), ns)
body = textwrap.dedent(
    source[source.index("            # 1) YOLO proposals") : source.index("            # update profiling counters")]
)
small = textwrap.dedent(
    source[source.index("    def _is_small(") : source.index("    with torch.inference_mode():\n        for idx_img")]
)
initial = """args=pipe.args
dev=pipe.device
model=pipe.model
yolo=pipe.yolo
model_dtype=pipe.dtype
MEAN,STD=pipe.mean,pipe.std
size_s=pipe.size
temperature=max(args.t,1e-6)
amp_enabled=pipe.fp16
T_all=pipe.lexicon.embeddings
vocab_all=pipe.lexicon.vocab
faiss_index=pipe.lexicon.index
T80,TNEG=pipe.t80,pipe.tneg
yolo2co80_tensor=pipe.yolo2co80
H_img,W_img=bgr.shape[:2]
bar=None
t_total0=_now()
outs_open_local=[]
prof={'timing':dict.fromkeys(['sum_yolo','sum_full_img','sum_roi_enc','sum_scoring_gate','sum_total'],0.0)}
"""
fn = "def original_image(pipe,bgr,image_id):\n" + textwrap.indent(
    initial + small + "\nfor once in [0]:\n" + textwrap.indent(body, "    ") + "\nreturn outs_open_local\n", "    "
)
exec(compile(fn, "original_image_body", "exec"), ns)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--images", required=True)
p.add_argument("--paths")
p.add_argument("--output", required=True)
p.add_argument("--limit", type=int, default=3)
cli = p.parse_args()
if cli.limit <= 0:
    p.error("--limit must be positive")
from promptfree_ovd.evaluation.datasets import image_manifest

pipeline = DetectionPipeline(resolve("C1", paths=cli.paths))
original_proposals = adapter.get_proposals
results = []
for item in image_manifest(cli.images, limit=cli.limit):
    image = Path(item["path"])
    image_id = item["image_id"]
    bgr = cv2.imread(str(image))
    a = pipeline.args
    with torch.inference_mode():
        proposals = original_proposals(
            bgr,
            pipeline.yolo,
            pipeline.device.index if pipeline.device.type == "cuda" else "cpu",
            a.score_thr,
            a.nms_iou,
            a.max_boxes,
            a.min_box_wh,
        )

    def fixed(*args, **kwargs):
        return tuple(x.copy() for x in proposals)

    adapter.get_proposals = fixed
    ns["get_proposals"] = fixed
    try:
        with torch.inference_mode():
            old = ns["original_image"](pipeline, bgr, image_id)
        new, _ = pipeline.predict(bgr, image_id)
    finally:
        adapter.get_proposals = original_proposals
    assert old == new, "Original and modular arithmetic differ with identical proposals"
    results.append(
        {
            "image_id": image_id,
            "candidate_boxes": len(proposals[0]),
            "detections": len(new),
            "all_output_fields_exact": True,
        }
    )
write_json(
    cli.output,
    {
        "scope": "C1 original per-image numerical body vs modular pipeline; identical cached real YOLO proposals",
        "results": results,
    },
)
print(json.dumps(results))
