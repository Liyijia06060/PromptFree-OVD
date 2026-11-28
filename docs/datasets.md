# Dataset preparation and scope

Configure external image/annotation paths in ignored `configs/paths.local.yaml`. Assets are read-only; annotation subsets and outputs go to the new run directory.

| Profile | Resources | Evaluation |
|---|---|---|
| coco | COCO val2017 + instances_val2017.json, 5000 images | Official COCO bbox AP |
| coco50 | explicit selected 50 images + filtered annotation JSON | COCO API on the selected subset |
| lvis | LVIS v1 validation JSON + corresponding COCO images | Official LVIS bbox AP/APr/APc/APf |
| cocoo_cartoon/handmake/painting/sketch/tattoo/weather | domain val2017 images + domain instances_val2017.json | COCO API separately per domain |
| voc2012 | JPEGImages + existing COCO80 conversion | COCO-style AP, not official VOC AP |
| kitti | training/image_2 + existing COCO80 conversion | COCO-style AP, not KITTI difficulty AP |
| cococ | separately prepared corruption images + corresponding GT | Missing local data/generator; external preparation required |

Official resources: [COCO](https://cocodataset.org/#download), [LVIS](https://www.lvisdataset.org/), [LVIS API](https://github.com/lvis-dataset/lvis-api). Obtain each dataset under its own terms. No dataset images are distributed.

Prepare a deterministic quick subset:

```console
python -m promptfree_ovd.cli prepare-subset --images data/coco/val2017 --annotations data/coco/annotations/instances_val2017.json --output outputs/prepared/coco50 --count 50
```

The output directory must not already exist. Only selected images are copied. Point the coco50 paths at the resulting images and annotations.json. A smaller `--set runtime.limit=3` run automatically creates `evaluation_gt.json` for exactly those IDs; it never uses a 5000-image metric denominator for three images.

LVIS filename resolution supports coco_url and noncontiguous IDs. Ambiguous IDs and decode errors are explicit failures. Inspect images.json for scope. The original VOC/KITTI conversion code was not found; external users must supply equivalent conversions and document coordinates, ignored/difficult/DontCare cases, omitted classes and split IDs. Exact conversion provenance remains unresolved.

COCO-O is not COCO-C. The six historical domains are COCO-O. A corruption benchmark requires separately documented corruption types/severities and data; it must not be inferred from these domains.
