# Modularization map

Managed inference does not import legacy/yuan10.py. Numerical kernels became ordinary explicit-input functions; lifecycle/resource management is new.

| Original main block | New callable |
|---|---|
| Model loading | load_yolo / load_clip / DetectionPipeline.__init__ |
| Global CLIP + candidates + RAM | retrieval.image_candidates.select_candidates |
| ROI + tiny encoding | features.roi_encoder.encode_regions |
| Region evidence | retrieval.region_naming.match_regions |
| Fusion/calibration/gating | gating.hallucination_gate.apply_gate |
| Score/fields/NMS/cap | postprocess.scoring.write_detections |
| Image association | evaluation.datasets.image_manifest |
| Checkpoints/run lifecycle | experiments.runner / tracking |

## Every original top-level function/class

| Source | Original line | Destination/disposition |
|---|---:|---|
| `yuan10.py:safe_write_json` | 25 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `yuan10.py:safe_read_json_list` | 41 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `yuan10.py:_SimplePBar` | 57 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `yuan10.py:make_pbar` | 92 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `yuan10.py:_prefer_local_ultralytics` | 113 | explicit models/yolo_proposals.load_yolo adapter |
| `yuan10.py:_setup_torch_safe_globals` | 137 | explicit models/yolo_proposals.load_yolo adapter |
| `yuan10.py:ddp_setup_if_possible` | 153 | raw legacy only; managed runner single-process |
| `yuan10.py:is_rank0` | 164 | raw legacy only; managed runner single-process |
| `yuan10.py:barrier` | 167 | raw legacy only; managed runner single-process |
| `yuan10.py:imgs` | 172 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `yuan10.py:shard_list` | 181 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `yuan10.py:infer_clip_size` | 184 | features/preprocessing.py |
| `yuan10.py:_crop_resize_cv2_rgb` | 193 | features/preprocessing.py |
| `yuan10.py:_preprocess_full_cv2_rgb` | 205 | features/preprocessing.py |
| `yuan10.py:_expand_xyxy` | 215 | features/preprocessing.py |
| `yuan10.py:_to_tensor_and_normalize` | 223 | features/preprocessing.py |
| `yuan10.py:nms_xyxy_np` | 235 | postprocess/nms.py |
| `yuan10.py:_size_bucket` | 272 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `yuan10.py:get_proposals` | 312 | models/yolo_proposals.py |
| `yuan10.py:build_text_embeds` | 340 | models/text_embeddings.py |
| `yuan10.py:build_text_embeds_aliases` | 361 | models/text_embeddings.py |
| `yuan10.py:_now` | 383 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `yuan10.py:_sync` | 386 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `yuan10.py:_parse_neg_words` | 400 | gating/negative_prototypes.py |
| `yuan10.py:main` | 414 | CLI + pipeline / runner / evaluation orchestration |
| `align_open_words_to_coco80.py:normalize_label` | 51 | evaluation/label_utils.py |
| `align_open_words_to_coco80.py:build_coco80_aliases` | 68 | evaluation/label_utils.py |
| `align_open_words_to_coco80.py:stream_json_or_jsonl` | 135 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `align_open_words_to_coco80.py:JsonListWriter` | 160 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `align_open_words_to_coco80.py:_require_clip` | 179 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `align_open_words_to_coco80.py:_encode_text_batch` | 184 | evaluation/label_utils.py |
| `align_open_words_to_coco80.py:load_coco_categories` | 201 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `align_open_words_to_coco80.py:_safe_float` | 213 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `align_open_words_to_coco80.py:_safe_int` | 220 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `align_open_words_to_coco80.py:main` | 227 | CLI + pipeline / runner / evaluation orchestration |
| `align_open_words_to_lvis.py:_safe_write_json` | 33 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `align_open_words_to_lvis.py:_load_json_or_jsonl` | 53 | strict utils/io, manifests and lifecycle; original helper retained in backup |
| `align_open_words_to_lvis.py:_norm` | 77 | evaluation/lvis_alignment.py |
| `align_open_words_to_lvis.py:_collect_lvis_name_maps` | 87 | evaluation/lvis_alignment.py |
| `align_open_words_to_lvis.py:_OpenCLIPTextEncoder` | 113 | evaluation/lvis_alignment.py |
| `align_open_words_to_lvis.py:main` | 167 | CLI + pipeline / runner / evaluation orchestration |
| `eval_coco.py:_ensure_dir` | 39 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_read_json` | 44 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_read_json_or_jsonl` | 49 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_write_text` | 70 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_write_csv` | 76 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_write_json` | 85 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_write_jsonl` | 91 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_safe_float` | 98 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_safe_int` | 105 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_iou_xywh` | 113 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_size_bucket` | 133 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_Silent` | 142 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_zero_coco_metrics` | 151 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_run_cocoeval` | 156 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_load_gt_img2gts` | 179 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_pick_field_value` | 228 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_compute_pred_records` | 259 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_quantile_bins` | 402 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_curve_by_quantiles` | 435 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:_topk_categories_by_hal` | 469 | evaluation/legacy_metrics.py (original importable helpers) |
| `eval_coco.py:main` | 496 | CLI + pipeline / runner / evaluation orchestration |
| `eval_lvis.py:_ensure_dir` | 40 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_write_text` | 45 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_write_json` | 51 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_write_csv` | 58 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_read_json` | 67 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_read_json_or_jsonl` | 74 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_expand_pred_inputs` | 91 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_to_int` | 116 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_iou_xywh` | 123 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_size_bucket` | 144 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_build_img2gt` | 153 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_sanitize_preds` | 167 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_match_outcome_and_counts` | 222 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_quantile_bins` | 351 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_curve_by_quantiles` | 384 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_topk_categories_by_hal` | 417 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_import_lvis_api` | 446 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_as_percent` | 464 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:_eval_lvis_metrics` | 475 | official lvis_metrics + shared reporting/legacy_metrics |
| `eval_lvis.py:main` | 497 | CLI + pipeline / runner / evaluation orchestration |

Arithmetic was migrated before formatting. Behavioral safety changes are separate in compatibility_notes.md. Runtime does not depend on code generation.
