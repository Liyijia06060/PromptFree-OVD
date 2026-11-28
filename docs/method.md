# Source-faithful numerical method

All detector/CLIP parameters and offline vectors are frozen. Prompt-free means no user-provided class list or query at inference. Fixed vocabulary and generic templates are used; there is no LLM generation or downstream training.

1. YOLO uses confidence .001, proposal IoU .70 and at most 300 boxes. The selected implementation defaults to image size 640. Its `boxes.conf` is exported as `objectness`: this is detector confidence, not a separately exposed objectness head.
2. Hard objectness filtering precedes ROI encoding. Optional pre-ROI threshold/top-k and shrink retain historical behavior, including keeping boxes when the optional prefilter selects nothing.
3. Global CLIP preprocessing uses OpenCV bicubic short-side resize, center crop and fixed CLIP normalization. ROI preprocessing expands then resizes directly to a square. Neither uses OpenCLIP's returned transform.
4. Relative area <.01 uses expansion `max(crop_expand,.08)`; <.04 uses `max(crop_expand,.04)`; otherwise expansion .016. This is active even in B0. Integer coordinates clamp to W-1/H-1 and exclusive slicing retains original boundaries.
5. Sharpening for area <.02 uses Gaussian sigma 1 and `1.5*ROI-.5*blur`. Tiny boxes <.005 use an additional .35 expansion and normalized `.5*local+.5*context` fusion. Ordinary ROI batches are 48; the original tiny batch is preserved intact.
6. Global logits cover the fixed 2260 words. C1 unions FAISS top-1024 with global top-300 using sorted `torch.unique`; the candidate set is not simply 300 words. CPU FAISS is supported; GPU FAISS is used only if its APIs exist.
7. Region logits are cosine similarity / .02. The CLIP-derived RAM-style prior adds `.08*tag_indicator+.04*global_logit`, using the top 24 scene tags. No separate RAM model is loaded.
8. Select top-1 open logit and softmax `p1`. Competitors whose text cosine >=.76 are suppressed when computing open margin. If all competitors are suppressed the legacy margin is +Infinity.
9. COCO80 support prototypes use the original five templates and alias list. `score_mode` selects probability/objectness/geometric fusion for gate support only. Small-box harmonic/min fusion can override it. YOLO agreement applies factor `1+alpha` or `1-alpha`; unknown classes get factor 1.
10. Open checks a logit floor and open margin; Margin80 checks support score and COCO80 logit margin; Hybrid ANDs the COCO80 conditions with open margin. Small support thresholds default to global+.01; Hybrid retains the global open-margin threshold.
11. Negative gating compares the RAM-adjusted open logit to the best of 35 background prototypes. It remains enabled in B0 and when the main gate is off.
12. Final score is always `p1*objectness`. Apply .0015 output threshold, descending sort, class-agnostic NMS at .6, then top 100. Labels and label IDs always refer to the selected lexicon.

Manuscript Eq. 17 clips calibrated score to [0,1], while code clips the multiplier to [0,1.5] and leaves support unclipped. Eq. 25 describes selectable output fusion; code fixes a product. These differences are preserved and disclosed. `show C1` prints all effective settings; `source_defaults.json` inventories every original parser option, including lifecycle/path options moved out of inference.
