# Experiment configuration inventory

The configuration registry preserves the baseline, gating variants, ablations, mapping controls, backbones and dataset protocols. [Parameter records](historical_commands.json) retain the source paragraph identifiers, explicit flags and inference marker used for configuration checks. Internal command transcripts, run identifiers and measured results are not distributed. A parameter record does not establish that an experiment was executed.

| Family | Purpose |
|---|---|
| B0-B5, C1 | Baseline and incremental method configurations |
| C0 | Closed-set detector control without open-vocabulary projection |
| A1-A11 variants | Controlled changes to C1; A9/A11c retain C1 defaults |
| A12 | Output-budget sweep |
| A13 | Coupled gate-threshold sweep |
| M0-M2 | Mapping-policy controls reusing compatible inference outputs |
| M3 | Independent inference with the restricted COCO80 lexicon |
| XB profiles | YOLOv10n, YOLOv10s and YOLOv8n backbone configurations |
| XD profiles | COCO subsets, COCO-O domains, COCO-C, LVIS, VOC and KITTI protocols |

Explicit flags combine with the unchanged source defaults. Use `python -m promptfree_ovd.cli show C1` to inspect resolved settings. All effective hyperparameters remain in the YAML profiles.

## Protocol distinctions

- B0 retains the original negative filtering and scale-aware crops even with the primary gate disabled.
- A12 uses output caps 10/20/50/100/200; A13 uses paired thresholds .03/.05/.07.
- M0/M1 legacy and standard mapping policies are explicit. M2 adds semantic projection; M3 changes the inference vocabulary.
- Cross-dataset OPENONLY profiles inherit the original defaults, including FAISS top-128 and adaptive top-k 16-64, rather than C1 retrieval settings.
- COCO-O has six domain profiles and is distinct from COCO-C, whose resources require separate preparation.
- LVIS uses its official evaluator. Generic-vocabulary and LVIS-adapted profiles are separate protocols; registration is not evidence of executed results.
- VOC/KITTI conversions and the legacy distributed entry point retain the limitations described in [compatibility notes](compatibility_notes.md).

See [experiment commands](experiments.md), [dataset preparation](datasets.md) and [verification procedures](verification.md). Quantitative results are withheld pending formal publication.
