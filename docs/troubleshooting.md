# Troubleshooting

- Missing model: point local YAML at an actual checkpoint; no mutable tag is automatically downloaded.
- Missing lexicon: restore the three bundled files in assets/lexicons/default and compare the SHA256 manifest; check any custom path override. LVIS requires its separate external bundle. COCO80 only enables the restricted M3 control.
- No GPU FAISS API: CPU IndexFlatIP is supported and recorded. Local CLIP/YOLO still use CUDA.
- Wrong model class: use a compatible YOLOv10 implementation and start a fresh process after changing ultralytics_root.
- No CUDA: explicitly select `--set inference.device=cpu --set inference.fp16=0`. CPU model throughput is unbenchmarked.
- OOM: reduce roi_bs or mapping clip_batch. Batch/precision changes may affect numeric parity; the original tiny-refinement batch is retained.
- LVIS np.float: the new adapter isolates the compatibility alias in accumulate; no global NumPy/site-packages modification.
- LVIS AP=-1: absent evaluable category/frequency/scale, not negative accuracy. Empty predictions are supported.
- Unsafe reuse rejected: match source limit/config/resources/environment, or create a fresh run. Concrete run directories avoid ambiguity.
- Stale lock: verify its PID has stopped before deleting .run.lock.
- Corrupt checkpoint: retained and rejected. A crash between checkpoint and manifest replacement can require a fresh run; safe refusal avoids uncertain reuse.
- Zero detections: valid output; its image remains in checkpoint and metric denominators. Missing images/decoding failures do not silently count as success.
- Infinity debug margins: historical JSON extension when all competitors are suppressed. Strict consumers may convert those debug fields explicitly; never alter the finite detector score silently.
- GPU decimals differ: original cuDNN benchmark/autocast is not bitwise deterministic. Matched-proposal kernel comparison isolates arithmetic from proposal variability.
- VOC/KITTI leaderboard mismatch: these profiles use COCO80-converted annotations, not native official metrics.
