# Hallucination diagnostics

At IoU .5 (configurable), each prediction is independently classified using maximum overlap with non-crowd GT:

- TP: same-category maximum IoU >= threshold.
- MC: any-category maximum >= threshold, but same-category maximum below it.
- HAL: maximum against every GT box below threshold.

Two predictions can both be diagnostic TP for one GT. Official COCO/LVIS AP uses its own one-to-one matching and ignore rules. Do not substitute these diagnostics for official precision/recall.

`HOR=HAL/(TP+MC+HAL)`; `FPPI=HAL/evaluated_images`. This FPPI does not count MC or all official false positives. Empty-output images remain in the denominator. Small/medium/large buckets use predicted area <32²/<96²/otherwise. HORs=HALs/small predictions; HORs_share=HALs/all predictions. Shares sum to HOR.

JSON uses fractions. Tables show HOR percentages. Official AP=-1 means absent evaluable groups. `hallu` retains the historical aligned-prediction scope; `raw_open_hallu` also includes unmapped outputs, assigned unknown category -1 for diagnostic purposes. Their geometric HAL remains meaningful.

LVIS is federated/incompletely annotated: official AP respects its negative/not-exhaustive categories; the legacy geometric HAL diagnostic does not. Unannotated true objects may be counted as HAL. Report this scope explicitly.

Bins/curves/classes use the original aggregation functions. Default bins and curves rank by score; objectness bins are explicit. A12 caps 10/20/50/100/200 and A13 paired thresholds .03/.05/.07 produce risk/coverage runs with measured predictions/image.
