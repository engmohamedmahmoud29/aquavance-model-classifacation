# أكوا فانس — موديل تصنيف المخلفات على سطح المياه

مشروع بايثون كامل لتصنيف المخلفات اللي الكاميرا بتاعت القارب بتشوفها على سطح المياه إلى تلات أصناف: **بلاستيك / ورق / غير ذلك**، مع احتمالية لكل صنف.

المشروع معمول علشان يتحط في تقرير مشروع التخرج ويتشغل على أي لابتوب من غير كارت شاشة.

---

## 0. النسخة الحالية: كاشف أجسام، مش مصنّف للإطار كله

اللوحة بقت بتشغّل **كاشف أجسام** (YOLOv8n متدرّب على صناديق مخلفات)، مش المصنّف القديم اللي كان بيحكم على الإطار كله. الفرق اللي بيبان للمستخدم:

| قبل | بعد |
|---|---|
| صنف واحد للإطار كله، ولازم يختار واحد من التلاتة حتى لو مفيش حاجة | كل جسم ليه صندوقه الخاص وصنفه واحتماليته |
| صناديق على شبكة التقسيم، كبيرة وبتحيط بالمنطقة مش بالجسم | الصندوق على حدود الجسم نفسه |
| صورة فاضية ترجع «بلاستيك 100%» | ترجع «مفيش مخلفات» لأن مفيش جسم عدّى حد الثقة |
| الورق والبلاستيك بيتلخبطوا لأن الموديل شاف مشاهد مش أجسام | اتدرّب على صناديق ورق وبلاستيك وغيرها، ومعاه إطارات ميه فاضية كأمثلة سلبية |

التفاصيل والأرقام في القسم 11 في آخر الملف. المصنّف القديم لسه موجود في الكود ومقارنته لسه في شاشة النتائج، بس اللوحة مش بتستخدمه.

---

## 1. الداتا

| البند | القيمة |
|---|---|
| الاسم | RealWaste |
| المصدر | UCI Machine Learning Repository — <https://archive.ics.uci.edu/dataset/908/realwaste> |
| الورقة | Single, Iranmanesh & Raad (2023), *Information* 14(12):633 — <https://www.mdpi.com/2078-2489/14/12/633> |
| الترخيص | CC BY-NC-SA 4.0 (غير تجاري، مع ذكر المصدر، والمشاركة بنفس الترخيص) |
| الحجم | 4,752 صورة JPEG، مقاس 524×524، 9 أصناف مواد |
| التحميل | `python scripts/download_data.py` — مفيش حساب ولا تسجيل، والـ SHA-256 متسجل في السكربت |

الأصناف التسعة بتتحول لتلاتة عن طريق `data.source_map` في `configs/default.yaml`:

| الصنف الأصلي | عدد الصور | الصنف النهائي |
|---|---|---|
| Plastic | 921 | plastic |
| Paper | 500 | paper |
| Cardboard | 461 | paper |
| Metal | 790 | other |
| Miscellaneous Trash | 495 | other |
| Vegetation | 436 | other |
| Glass | 420 | other |
| Food Organics | 411 | other |
| Textile Trash | 318 | other |

**مهم:** الداتا دي مصوّرة في منشأة إعادة تدوير على أرض صلبة، مش على سطح مياه. الأداء على ميه عاكسة وشمس مش مقاس هنا، وده أول بند في القيود تحت.

## 2. الموديلات اللي اتقارنت

| الموديل | الفكرة | الإعداد |
|---|---|---|
| Logistic Regression | خطي على بكسلات 32×32 | `class_weight="balanced"` |
| CNN من الصفر | 3 بلوكات conv + BatchNorm، 0.57M بارامتر | 64×64، 6 epochs |
| MobileNetV3-Small | transfer learning من ImageNet | 128×128، مرحلة A (frozen) 3 epochs + مرحلة B (آخر 3 بلوكات) 2 epochs |

class weights محسوبة من الـ train: `w_c = N / (K · n_c)` علشان الصنف الأكبر («غير ذلك»، 60% من الداتا) ميسيطرش.

## 3. النتايج على الـ test

| الموديل | accuracy | macro-F1 | top-2 accuracy | F1 بلاستيك | F1 ورق | F1 غير ذلك | زمن التدريب | زمن الاستدلال |
|---|---|---|---|---|---|---|---|---|
| MobileNetV3-Small (transfer, 128px) | 0.815 | 0.785 | 0.965 | 0.697 | 0.797 | 0.861 | 106s | 2.93 ms |
| CNN من الصفر (64px، 6 epochs) | 0.669 | 0.647 | 0.923 | 0.556 | 0.654 | 0.731 | 291s | 4.44 ms |
| Logistic Regression (32px) | 0.592 | 0.533 | 0.864 | 0.458 | 0.442 | 0.700 | 25s | 0.02 ms |

مجموعة الاختبار: 713 صورة (plastic 138، paper 145، other 430)، مفيش أي صورة منها دخلت في التدريب أو الـ validation.

**الخلاصة:** الـ transfer learning فرق **+0.25 macro-F1** عن التدريب من الصفر (+0.15 accuracy)، و**+0.25** عن الموديل الخطي، وهو الأسرع في الاستدلال كمان (2.9 ms للصورة على CPU). أضعف صنف عنده البلاستيك (F1 0.70): 31 صورة بلاستيك اتقال عليها «غير ذلك» مقابل 6 ورق، وده متوقع لأن البلاستيك الشفاف بيبان زي أي حاجة.


## 4. التركيب والتشغيل

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

python scripts/download_data.py     # تحميل الداتا (~657 ميجا، مرة واحدة)
python scripts/prepare_data.py      # كاش الصور + التقسيم (ثواني)
jupyter lab notebooks/aqua_vance_waste_classifier.ipynb
```

أو تشغيل النوتبوك من غير واجهة:

```bash
jupyter nbconvert --to notebook --execute notebooks/aqua_vance_waste_classifier.ipynb --output executed.ipynb
```

## 5. هيكل المشروع

```
aqua-vance-waste-classifier/
├── configs/default.yaml          كل الإعدادات: المسارات، الأصناف، الهايبربارامترز
├── notebooks/
│   └── aqua_vance_waste_classifier.ipynb   النوتبوك الكامل (EDA → تدريب → تقييم → استدلال)
├── src/aquavance/
│   ├── config.py                 إعدادات typed من الـ YAML
│   ├── data.py                   فهرسة، كاش، تقسيم stratified، Dataset
│   ├── models.py                 MobileNetV3 transfer + SmallCNN من الصفر
│   ├── engine.py                 حلقات تدريب/تقييم، مقاييس، checkpoints
│   ├── baselines.py              Logistic Regression
│   ├── inference.py              صورة → صنف + احتمالات
│   ├── plots.py                  كل الرسومات
│   └── utils.py                  seed، device، توقيت، JSON
├── app/                          local dashboard (FastAPI + Jinja + bundled CSS/JS)
│   ├── main.py                   الراوتس والشاشات التلاتة + /api/predict
│   ├── settings.py               المسارات والحدود (typed)
│   ├── presentation.py           كل النصوص العربية وأسماء الرسومات
│   ├── schemas.py                عقود الـ JSON API
│   ├── services/classifier.py    تحميل الـ checkpoint مرة واحدة + استدلال thread-safe
│   ├── services/reports.py       قراءة metrics.json و comparison.csv و splits.csv
│   ├── templates/                base, demo, live, results
│   └── static/                   css, js, خط Noto Sans Arabic (كله محلي)
├── run_dashboard.py              أمر التشغيل: python run_dashboard.py
├── scripts/
│   ├── download_data.py          تحميل الداتا والتحقق منها
│   └── prepare_data.py           كاش الصور + ملف التقسيم
├── data/                         الداتا (مش متحفظة في الجيت) + مكان صور القارب
├── artifacts/                    checkpoints، تاريخ التدريب، splits.csv
└── reports/                      metrics.json، comparison.csv، figures/
```

## 6. دالة الاستدلال (اللي القارب هينده عليها)

```python
from aquavance.inference import load_model, predict_image

model, meta = load_model("artifacts/transfer_finetune_best.pt")
result = predict_image("frame.jpg", model, meta)

# {
#   "label": "plastic",
#   "confidence": 0.87,
#   "probabilities": {"plastic": 0.87, "paper": 0.09, "other": 0.04}
# }
```

لو أعلى احتمالية واطية، خلي نظام التحكم يرميها في سلة «غير ذلك» بدل ما يخمّن.

## 7. صور الكاميرا بتاعتنا

الداتا العامة مش كفاية للقارب. حط صور من الكاميرا في:

```
data/custom/plastic/
data/custom/paper/
data/custom/other/
```

وبعدها أعد التقسيم والتدريب. التفاصيل في `data/README.md`.

## 8. القيود

1. **فجوة المجال:** RealWaste على أرض صلبة، والكاميرا هتشوف ميه. الأرقام دي مش تقدير مباشر لأداء القارب.
2. **عدم توازن الأصناف:** «غير ذلك» 60% من الداتا. متعالج بـ class weights وmacro-F1، لكنه بطبيعته «كل حاجة تانية».
3. **CNN من الصفر على 64×64 و6 epochs** بسبب ميزانية CPU — الرقم سقف تقديري مش أفضل أداء ممكن.
4. **مفيش تحقق من تكرار نفس الجسم** بين train و test (التقسيم على مستوى الصورة).
5. **تشغيل واحد ببذرة ثابتة** (seed = 42)، مفيش تكرار على بذور مختلفة ولا confidence interval.
6. **زمن الاستدلال** مقاس على CPU سيرفر، مش على الراسبيري باي.

## 9. تشغيل تاني من غير ما تبدأ من الصفر

كل epoch بيتحفظ في `artifacts/`. لو التدريب اتقطع، شغّل النوتبوك تاني وهو بيكمل من آخر epoch. لو عايز تبدأ من الأول:

```bash
rm -rf artifacts/*.pt artifacts/*.json
```

## 10. Local dashboard

A local web application that opens in the browser, runs without a network
connection, and reuses the trained checkpoint and the code in `src/aquavance`.
It never retrains anything.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python run_dashboard.py
```

The terminal prints the address: **http://127.0.0.1:8000**. Stop with `Ctrl+C`.

| Screen | Path | What it does |
|---|---|---|
| Upload | `/` | Drop or choose an image; returns the predicted class, the probability of every class, and a tiled region analysis |
| Live camera | `/live` | Opens the webcam, classifies the centre region several times per second, and paints the tiled regions over the video |
| Results | `/results` | Model comparison, confusion matrices, per-class precision/recall/F1, dataset split, source-class mapping, training curves, limitations |

- **Port:** `python run_dashboard.py --port 8080`. **API docs:** `/api/docs`.
- **Tiled region analysis.** The classifier labels one crop at a time; tiling
  slides half-frame windows over the frame (`POST /api/analyze`). Neighbouring
  tiles with the same label are merged into rectangles that partition the frame,
  so region boxes never overlap, and each region gets a single label placed so
  it never covers another one. It is a classifier
  applied to crops, not an object detector: it cannot separate two touching
  objects inside one tile, find objects smaller than a tile, or recover an
  object split across a tile edge.
- **Nothing here.** A tile with almost no edges (open water, sky, plain
  ground) is not sent to the model at all; it is reported as *nothing here*.
  The test is the share of pixels whose gradient is below 3/255, measured on
  the tile itself (`aquavance.tiling.flat_fraction`), not a learned class. It
  removes the labels that used to appear on flat, empty water and sky. It
  cannot remove one from a surface that genuinely has texture: a concrete wall,
  rippled water, a cloudy sky and a field of bottles all pass the gate and are
  then classified, and the checkpoint is wrong on all four.
- **No network at runtime.** The Inter font, the CSS and the JavaScript are all
  in `app/static/`; the report figures are served by the same process.
- **Camera requirement.** `getUserMedia` needs `localhost` or HTTPS. That is a
  browser rule, not a setting in the dashboard.
- **Model loading.** The checkpoint loads once at start-up; inference is about
  7-10 ms per image on a laptop CPU. The live screen lowers its rate instead of
  queueing frames when the CPU is busy.
- **Generated files.** `artifacts/splits.csv` and the image cache are produced
  per machine by `scripts/prepare_data.py` and are not committed; the served
  checkpoint is committed so a fresh clone runs without retraining.
- **Domain gap.** The dashboard reports the model as trained: landfill
  photographs. On 23 openly licensed images of plastic waste floating on water,
  the current model calls plastic 1 out of 23 times (4.3%). See
  `data/water/README.md`. Boat-camera frames in `data/custom/` are what close
  that gap.

### Domain gap: what the numbers say

The checkpoint is trained on landfill photographs, so it does not transfer to
waste floating on water:

| evaluation set | plastic recall |
|---|---|
| RealWaste test split (landfill) | 81.5% accuracy, macro-F1 0.785 |
| 23 curated open water-surface images (plastic-dominated) | 1/23 = 4.3% |
| after adapting on 19 open water frames, held out on 11 frames from other rivers | 2/11 = 18.2% |

The adaptation step is `scripts/finetune_water.py` (last three blocks plus the
head, replay from the landfill training split; landfill accuracy stays at
81.9-82.0%, so nothing is forgotten). The 11-image caveat matters: one image is
worth 9 points, and three epochs reach the same result as ten, so the water
column is a direction, not a measurement. The same script runs unchanged on
boat-camera frames once `data/water/train/<class>/` holds real captures; that is
the only way to turn these numbers into a claim about the boat.

Architecture: the web layer (`app/main.py`) talks only to `app/services/`, and
the services call the existing `aquavance.inference` and `aquavance.tiling`
modules, so preprocessing and tiling are defined once.

### Region analysis on real photographs (2026-12-14)

The upload screen was labelling empty water, sky and concrete as a material,
and printing one label per tile on top of its neighbours. Both are fixed, and
the numbers below are what the fixed pipeline does on the twelve openly
licensed water-surface photographs that are not in any training split.

| check | before | after |
|---|---|---|
| labels on flat tiles (open water, sky) | a material on 44% of them | 0: the emptiness gate reports *nothing here* |
| labels on textured background (concrete, rippled water, cloudy sky) | a material | still a material - see the limits below |
| overlapping labels and boxes | common: one label per tile, and neighbouring boxes on top of each other | regions partition the frame exactly, so no two boxes can overlap |
| tiles per frame | 6x4 = 24 small tiles | 3x2 = 6 half-frame tiles |
| tiles judged empty on 12 water photographs | none: every tile was classified | 22 of 72 tiles (31%) |
| material regions across the same 12 photographs | 27 (many of them a single tile, the shape a false label takes on concrete or foliage) | 11, and a material now needs two adjacent tiles that agree |
| plastic tiles on the same 12 photographs | 17/248 tiles, plastic dominant on 1 of 12 frames | 2/72 tiles, plastic dominant on 1 of 12 frames |

A material label also needs two adjacent tiles that agree. One tile on its own
is the shape most false labels take on a background surface - a patch of
concrete, a tree, a ripple - so a lone tile is reported as *uncertain* rather
than named.

Class meaning, for the dashboard screens: *plastic* is plastic bottles,
*paper* is cartons and cardboard, *other* is an object the model cannot place,
and *nothing here* means the tile held no object at all.

What is **not** fixed, and no amount of tiling or thresholds fixes: the
checkpoint does not recognise bottles lying on water. On those twelve frames it
calls the bottle fields *paper* or *other*. The same failure appears at three
crop scales (full frame, half, quarter: plastic wins on 1/12, 0/12, 1/12
frames), so it is not a tile-size problem, and a stock COCO bottle detector
finds no bottles in these wide river shots either. The cause is the training
domain: RealWaste is single objects photographed on a landfill floor. Fixing it
needs frames from the boat camera, not tuning:

- 50-100 frames per class (plastic bottles, cartons/cardboard, other objects)
  taken with the actual camera at the actual height and angle, plus 50 empty
  water frames;
- `scripts/finetune_water.py` already fine-tunes the checkpoint on such frames
  and keeps the landfill accuracy;
- for scattered bottles specifically, a bottle detector trained on bounding
  boxes (a few hundred annotated frames) is the right tool, because the object
  is smaller than any sensible tile.

### Field model: trained for photographs, not for the landfill split

The dashboard now serves `artifacts/field_model.pt`, a four-class
MobileNetV3-Small (`plastic` / `paper` / `other` / `empty`) trained on openly
licensed photographs instead of on RealWaste alone. The RealWaste checkpoint
stays in `artifacts/transfer_finetune_best.pt` and still backs the report
numbers in section 3; it is not what the dashboard uses any more.

Training data (frame-level labels only, no bounding boxes, no hand annotation):

| source | licence | what it contributes | images used |
|---|---|---|---|
| Wikimedia Commons, categories *Plastic pollution* and *Plastic waste* | per file, recorded in the download manifest | scenes of plastic waste on water and on land | 144 |
| English Wikipedia article media (*Plastic pollution*, *Marine debris*, *Marine plastic pollution*, *Beach cleanup*, *Litter*, *Cardboard*, *Corrugated fiberboard*, *Landfill*) | per file | plastic, carton and landfill scenes | 108 |
| Wikipedia article media for water, sky, sand (*Sea*, *Ocean*, *Lake*, *River*, *Pond*, *Canal*, *Beach*, *Water*, *Sky*, *Sand*) | per file | empty water, sky and ground | 201 |
| TrashNet (`garythung/trashnet` on Hugging Face) | MIT | paper, cardboard, glass, metal and trash objects | 400 |
| Underwater trash set (`karanwxlia/Underwater-Trash-Detection-Dataset`, Roboflow `utd2-hyo53` v8) | CC BY 4.0 | waste photographed in water | not used in the final model |

Measured on the twelve openly licensed water-surface photographs that are in
no training split (verified: zero file-title overlap between the test photos
and the training pool), every one of them a plastic-dominated scene:

| model | says plastic |
|---|---|
| RealWaste checkpoint (previous dashboard model) | 1 / 12 |
| field model, whole frame | 7 / 12 |
| field model, tiled dashboard pipeline | 5 / 12 |

Both of the photographs he sent from his laptop now come out as plastic
(0.61 and 0.68) where the old model said paper and other.

What this model still gets wrong, in the same measurement: it calls five of
the twelve plastic scenes *empty*, and the validation split shows the same
confusion in the other direction (clean water called plastic). The test set is
twelve photographs, so these are counts, not percentages worth quoting to two
decimals. It is a real improvement on his complaint and it is not a solved
problem: the next step is more labelled river-surface frames, which the same
`scripts/finetune_water.py` and the same folder layout can absorb.

### Detector experiment: what was tried and what it measured

A YOLOv8n detector was fine-tuned on TACO (Trash Annotations in Context, repo
`pedropro/TACO`, MIT toolkit): 1,500 openly licensed images, 4,220 boxes,
mapped to the same three classes (plastic / paper / other). 320 px, batch 16,
100 epochs, CPU only. It was measured on the same fixed sets as the field
model, and it was not shipped, because it did not beat the classifier.

| on the fixed test sets | plastic scenes (70) | clean-water false positives (116) | his 12 photos |
|---|---|---|---|
| field model (shipped) | 49 | 38 | 7 |
| detector, conf 0.20 | 17 | 29 | 5 |
| detector, conf 0.35 | 10 | 16 | 3 |
| hybrid: classifier proposes, detector confirms (conf 0.20) | 10 | 8 | 2 |

The detector's one advantage is precision: the hybrid keeps 10 of the 46
correct scenes while dropping 30 of the 38 false ones. Its cost is recall - it
keeps only a fifth of the correct scenes - so as a product it is worse than the
classifier alone. That is why the dashboard still serves `field_model.pt`.

One correction to this table: an earlier pass recorded the field model at 46
of 70 plastic scenes. That pass resized to 145 px before the 128 px centre crop
where the shipped inference path (`build_eval_transform`) rounds to 146, and
three scenes fall on different sides of the argmax between the two. The shipped
path scores 49, which is the figure used above and in the sections below; the
detector still loses by a wide margin either way.

Why it under-performs, in one line: TACO boxes are close-up litter on land and
streets, and on a wide river-surface frame the detector's boxes land on texture
rather than on the waste, so its confidence carries little information about
whether the classifier was right.

What would change the answer: boxes drawn on river-surface frames (the same
kind of photograph the boat will see), a few hundred of them; the training and
evaluation code in this repository would then run unchanged.

### Zero-shot detection: text prompts instead of training (2026-12-14)

The next thing tried was a text-prompted open-vocabulary detector, so that no
new annotation was needed: GroundingDINO-tiny (`IDEA-Research/grounding-dino-tiny`,
transformers 4.46.3, CPU), prompted with "plastic bottle. plastic waste.
plastic bag. bottle. carton. cardboard. trash in water. litter.". Each frame is
resized to a 512 px shortest edge (the default 800 px input exhausts a 2 GB
box), one frame at a time, about 4.6 s per frame.

| on the fixed test sets | plastic scenes (70) | clean-water false positives (116) | his 12 photos |
|---|---|---|---|
| field model (shipped) | 49 | 38 | 7 |
| zero-shot, threshold 0.30 | 61 | 38 | 11 |
| zero-shot, threshold 0.32 | 54 | 34 | 10 |
| zero-shot, threshold 0.36 | 47 | 27 | 8 |

At 0.32 it is ahead of the shipped model on both counts, and it recovers four of
the five of his photos the field model calls empty (c001, c007, c018, c024).
It is still not shipped, for two reasons that are about the product rather than
the numbers. First, it cannot run in this app: a 700 MB model answering in 4.6 s
per frame on one CPU, against a 10 MB MobileNet that answers in milliseconds.
Second, what it draws is not what the dashboard shows. At 0.30 it returns 1-2
boxes covering 25-50% of the frame, labelled with phrase soup such as "plastic
bottle plastic bag carton cardboard" or "trash water" - it marks the
debris-covered stretch of river, it does not localize items on a wide shot. An
overlay of half-frame blobs would look worse to the user than the region
overlay that is live now.

### Auto-labelling with the zero-shot detector (2026-12-14)

If the detector cannot be the product, it could still label training data. 114
pollution frames and 112 calm-water frames were downloaded from Wikimedia
Commons categories disjoint from the test sets (Plastic pollution, Litter,
Water pollution in India; Reservoirs). The detector labelled all of them: 69
pollution frames scoring 0.36 or more were added to the pool as plastic scenes,
and 28 calm-water frames scoring under 0.20 were added as empty scenes. The
shipped model was then fine-tuned on that enlarged pool (855 -> 952 images).

| on the fixed test sets | plastic scenes (70) | clean-water false positives (116) | his 12 photos |
|---|---|---|---|
| field model (shipped) | 49 | 38 | 7 |
| + wide scenes, both classes, 12 epochs, lr 1e-4 | 38 | 8 | 0 |
| + wide plastic scenes only, 6 epochs, lr 3e-5 | 43 | 15 | 3 |

Both variants move the model in the same direction: it learns that a wide,
calm water surface is empty, which is why the clean-water false positives fall
so far, and it pays for that by dropping plastic scenes and most of his photos.
Neither beats the shipped model on both counts, so neither is shipped and
`artifacts/field_model.pt` is unchanged.

The lesson is the same one the detector experiment taught: the missing signal is
not more unlabelled wide shots, it is correct labels on wide shots of water with
waste in it. Auto-labelling with this detector cannot supply them, because on
exactly those frames the detector's own call is a half-frame blob rather than an
item.

---

## 11. كاشف الأجسام: الداتا، التدريب، والنتايج

### ليه اتنقلنا من مصنّف لإطار كامل لكاشف أجسام

المصنّف القديم كان بياخد الإطار كله ويطلع صنف واحد باحتمالية. ده كان بيسبب تلات مشاكل شوفناها في الاستخدام الفعلي:

1. **لازم يختار صنف.** حتى لو الصورة فيها ميه فاضية، الموديل لازم يقول بلاستيك أو ورق أو غير ذلك، فبيطلع «بلاستيك 100%» على صورة مفيهاش حاجة.
2. **الصندوق مش على الجسم.** التقسيم (tiling) بيرسم صندوق على شبكة مربعات، فالصندوق بيحيط بمنطقة مش بالجسم نفسه.
3. **البلاستيك والورق بيتلخبطوا.** الموديل كان متدرّب على مشاهد واسعة، فكان بيقرا الميه والانعكاس مش المخلفات.

الكاشف بيحل التلاتة من جذورها: كل جسم ليه صندوقه، وكل صندوق ليه صنفه واحتماليته، وإطار من غير مخلفات بيرجع قائمة فاضية — يعني «مفيش مخلفات» بقت إجابة ممكنة.

### الداتا

| البند | القيمة |
|---|---|
| الاسم | GARBAGE CLASSIFICATION 3 |
| المصدر | Roboflow Universe — <https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2> |
| الترخيص | CC BY 4.0 |
| الحجم المتاح | 10,464 صورة بصناديق حول الأجسام |
| اللي استخدمناه | 2,400 صورة تدريب + 500 تحقق |
| الأصناف الأصلية | biodegradable, cardboard, glass, metal, paper, plastic |
| التحويل | plastic → plastic، paper + cardboard → paper، glass + metal + biodegradable → other |

زيادة على كده:

- **96 إطار ميه فاضية** (وبعضها مقصوص لـ 96 إطار) اتضافوا كأمثلة سلبية بدون أي صناديق. ده اللي بيعلم الموديل إن الميه لوحدها مفيهاش مخلفات.
- **700 مشهد ميه صناعي**: قصاصات أجسام حقيقية من نفس الداتا اتلزقت على صور ميه حقيقية، والصندوق معروف بالظبط لأن مكان اللزق معروف (`scripts/make_water_scenes.py`). ده تحسين (augmentation) مش داتا جديدة، والغرض منه إن الموديل يتعلم شكل المخلفة وهي عايمة، لأن الداتا الأصلية مصوّرة على أرض صلبة.

الصور نفسها مش موجودة في الريبو، فيه manifest بالترخيص والرابط لكل صورة: `data/detection_eval/manifest.csv`، و`scripts/fetch_detection_eval.py` بينزّلها تاني.

### التدريب

| البند | القيمة |
|---|---|
| الموديل | YOLOv8n (transfer learning من COCO) |
| الدقة | 320×320 |
| الداتا | 3,196 صورة تدريب (2,400 حقيقية + 700 مشهد ميه صناعي + 96 خلفية) و500 للتحقق |
| البيئة | CPU بس، من غير كارت شاشة |
| إعدادات | batch 8، cosine LR، mosaic مع إغلاقها في آخر الإيبوكات |

### النتايج

| المجموعة | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| كل الأصناف (split التحقق) | 29.9% | 26.7% | 19.2% | 11.8% |
| بلاستيك | 21.5% | 24.4% | 12.2% | 7.2% |
| ورق | 17.4% | 38.2% | 25.1% | 17.5% |
| غير ذلك | 50.7% | 17.5% | 20.3% | 10.6% |

| صور حقيقية | عدد الصور | صور طلعت فيها كشف | الأجسام اللي اتلقطت |
|---|---|---|---|
| بلاستيك عايم على الميه | 17 | 4 | ورق 25 · بلاستيك 4 |
| ورق وقوارير على الأرض | 24 | 11 | ورق 11 · بلاستيك 3 |
| ميه فاضية (المفروض تفضل فاضية) | 12 | 0 | ولا حاجة |

### اللي اتحسن واللي ما اتحسنش

اللي اتحسن، مقاس على نفس الصور اللي بتشوفها الكاميرا:

1. **الصندوق بقى على الجسم.** قبل كده الصندوق كان بيغطي 85–100% من الإطار (صندوق واحد كبير). دلوقتي على صور المخلفات الحقيقية الصناديق بقت في حدود 60×35 و170×143 بكسل في إطار 1280×853، يعني على الجسم نفسه. وأي صندوق أكبر من 45% من الإطار بيتعامل معاه كتخمين على المشهد ومش بيتعرض كجسم.
2. **الإطار الفاضي بقى بيرجع «مفيش مخلفات».** على 12 صورة ميه فاضية، صفر صورة طلعت فيها أي كشف. قبل ما نضيف الإطارات السلبية للتدريب كانت 8 من 12 بترجع كشف غلط.
3. **الورق بقى بيتقرا كورق في مشاهد الورق.** على 24 صورة ورق ومخلفات على الأرض، 11 صورة طلع فيها كشف، و11 من 14 جسم اتسمّوا ورق.

اللي ما اتحسنش، وده لازم يتقال بصراحة:

1. **البلاستيك العايم على الميه لسه ضعيف.** على 17 صورة بلاستيك عايم، 4 صور بس طلع فيها كشف، و25 من 29 جسم اتسمّوا ورق مش بلاستيك. يعني مشكلة «بيقول بلاستيك على كل حاجة» اتحولت لمشكلة تانية: على الميه بيميل يقول ورق.
2. **معدل الكشف على صور الميه الحقيقية منخفض** (4 من 17). الموديل بقى بيسكت بدل ما يخمّن، وده أصدق، بس معناه إنه بيفوّت مخلفات كتير لسه.
3. **دقة الصناديق نفسها متوسطة.** mAP@50 على split التحقق 19.2% بعد إيبوكين بس، والتدريب على CPU واحد في الساعة. الرقم ده هيعلى بإيبوكات أكتر، بس مش هو المشكلة الأساسية.

**سبب الفرق:** الداتا المتاحة كلها مخلفات مصوّرة على أرض صلبة (رصيف، شاطئ، مصنع). إحنا ضفنا 700 مشهد ميه صناعي بقص ولزق أجسام حقيقية على صور ميه حقيقية، وده علّم الموديل مكان الجسم وإن الميه لوحدها مش مخلفة، لكنه مش بديل عن صور حقيقية لمخلفات عايمة على ميه بزاوية كاميرا القارب. الأرقام فوق بتقول ده بالظبط.


### القيود والخطوة اللي بعدها

اللي هيقفل الفرق مش موديل أكبر، ده داتا من عين الكاميرا نفسها:

1. **200–300 فريم من كاميرا القارب** (أو من موبايله وهو بيصوّر مخلفات على الميه) مع صناديق. ده اللي بيعلّم الموديل الفرق بين البلاستيك والورق وهما عايمين، وبيقلل التفويت.
2. لحد ما الداتا دي تيجي، الاستخدام الأمثل للموديل الحالي: **يشتغل كمنبّه مش كعدّاد.** يعني يقول «فيه حاجة» ويوريك مكانها، والمشغّل يقرر بنفسه. الشاشة نفسها بتقول «مفيش مخلفات» لما مفيش جسم واضح، وده سلوك مقصود مش خطأ.
3. لو المطلوب في التقرير رقم واحد، فالرقم اللي يتكتب هو mAP@50 على split التحقق (19.2%) مع توضيح إنه بعد إيبوكين على CPU، وإن الأرقام على صور الميه منفصلة وأقل، ومكتوبة فوق في نفس الجدول.
