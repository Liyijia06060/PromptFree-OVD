# Architecture

`DetectionPipeline.predict(image, image_id)` accepts a BGR array or image path and returns `(list[Detection], profile)`. It never reads annotations or performs taxonomy projection. `InferenceConfig` retains source flag names to avoid lossy parameter translation.

```mermaid
flowchart LR
 I[Image] --> Y[Frozen YOLO proposals]
 I --> G[Frozen CLIP global encoder]
 V[Fixed vocabulary + FAISS] --> C[Candidate words]
 G --> C
 Y --> R[Scale-aware ROI + tiny refinement]
 R --> E[Frozen CLIP region encoder]
 E --> N[Open lexical matching]
 C --> N
 E --> P[COCO80 support + agreement]
 N --> H[Hybrid gate]
 P --> H
 H --> B[Negative prototypes / score / NMS / cap]
 B --> O[Free-form detections]
 O -. evaluation only .-> M[Taxonomy projection]
 M --> A[Official AP + risk diagnostics]
```

| Boundary | Responsibility |
|---|---|
| models | Trusted local model loading; frozen proposals and text embeddings |
| features | RGB normalization, original context crops, sharpening and tiny fusion |
| retrieval | Lexicon validation, global candidates, region logits and margins |
| gating | COCO80/negative support and reliability decisions |
| postprocess | Product score, full debug JSON and class-agnostic NMS |
| evaluation | Image manifests, taxonomy projection, official metrics and diagnostics |
| experiments | Resource identity, locks, checkpoints, stages, sweeps and comparisons |

Discovery, resolution and dry-run do not load GPU models. Heavy imports occur only for relevant operations. Runtime code does not import the original research tree. External model implementations and assets are explicit resources. The wheel includes all YAML profiles under its environment's `share/promptfree-ovd/configs`; editable installs use repository configs. Relative resource paths resolve from the caller's working directory.
