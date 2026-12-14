# Water-surface evaluation set

A small, openly licensed set of images showing waste floating on water, used to
measure the domain gap between the training corpus (landfill photographs) and
the boat camera.

## What is here

- `water_eval_manifest.csv` — one row per image: the Commons file title, the
  licence, the Commons page URL, the hand label (`plastic`), the model
  prediction and its probabilities. The images themselves are not redistributed
  here; `scripts/fetch_water_images.py` re-downloads them from the URLs.

## How the set was built

1. `python scripts/fetch_water_images.py` queries the Wikimedia Commons API
   with twelve search phrases about floating waste and keeps only files whose
   licence is CC0, CC BY, CC BY-SA or public domain, downloading an 800 px
   thumbnail plus licence and author metadata.
2. The 144 candidates were reviewed by eye. Most were off-topic (boats,
   harvests, geysers) and the usable ones are dominated by one Manila river
   scene with many near-duplicate frames.
3. 23 scene-spread images of plastic-dominated waste on water were kept and
   labelled `plastic`.

## Result with the current model

| metric | value |
|---|---|
| images | 23 |
| predicted plastic | 1 (4.3%) |
| predicted paper | 9 |
| predicted other | 13 |
| mean P(plastic) | 0.125 |
| mean P(paper) | 0.355 |
| mean P(other) | 0.521 |

The model was trained on photographs taken inside a waste-processing facility on
solid ground. Floating debris on water is a different visual domain, and this
table is the size of that gap. It is the reason a plastic item photographed in
water can be labelled paper.

## Fine-tuning experiment

`scripts/finetune_water.py` adapts the last three MobileNetV3 blocks plus the
classifier head, with replay from the original landfill training split so the
known classes are not forgotten. Measured on 11 held-out water frames from
rivers that do not appear in the training frames:

| model | water plastic recall | landfill test accuracy |
|---|---|---|
| delivered checkpoint | 0/11 = 0.0% | 81.5% |
| + 3 epochs | 2/11 = 18.2% | 82.0% |
| + 10 epochs | 2/11 = 18.2% | 81.9% |

Three epochs and ten epochs give the same result: 19 training frames are the
bottleneck, not the recipe. One image is worth 9 points on an 11-image set, so
treat the water column as a direction, not a measurement.

## Folder layout used by the fine-tuning script

```
data/water/
├── train/plastic/   # Marilao river frames, weak-labelled plastic
├── eval/plastic/    # scene-disjoint frames from other rivers
└── water_eval_manifest.csv
```

The images are not committed (they are third-party Commons files); recreate
them with `scripts/fetch_water_images.py` and the manifest.

## Adding your own camera photos

Drop boat-camera frames into the main dataset folder and retrain:

```
data/custom/plastic/
data/custom/paper/
data/custom/other/
```

Aim for at least 50-100 images per class, taken with the actual camera, at the
actual mounting angle and height, in the light conditions the boat operates in.
Those frames are the only way to make the reported accuracy mean something for
the boat.
