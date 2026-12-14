# أكوا فانس — موديل تصنيف المخلفات على سطح المياه

مشروع بايثون كامل لتصنيف المخلفات اللي الكاميرا بتاعت القارب بتشوفها على سطح المياه إلى تلات أصناف: **بلاستيك / ورق / غير ذلك**، مع احتمالية لكل صنف.

المشروع معمول علشان يتحط في تقرير مشروع التخرج ويتشغل على أي لابتوب من غير كارت شاشة.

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
├── app/                          لوحة التحكم المحلية (FastAPI + Jinja + CSS/JS جوه static)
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

## 10. لوحة التحكم المحلية (Dashboard)

لوحة ويب محلية بتفتح في المتصفح، بتشتغل من غير إنترنت، وبتستخدم نفس الـ checkpoint ونفس كود `src/aquavance` — مفيش أي إعادة تدريب.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python run_dashboard.py
```

التيرمنال بيطبع العنوان: **http://127.0.0.1:8000** — افتحه في المتصفح. للإيقاف `Ctrl+C`.

| الشاشة | الرابط | بتعمل إيه |
|---|---|---|
| صورة | `/` | ترفع صورة أو تسحبها بالماوس، وترجع الصنف + احتمالية كل صنف + درجة الثقة + زمن الاستدلال |
| كاميرا مباشرة | `/live` | تفتح الكاميرا من المتصفح، تقصّ المربع اللي في نص الشاشة، وتبعت الفريم للموديل 3–5 مرات في الثانية |
| النتائج | `/results` | مقارنة الموديلات، مصفوفة الالتباس لكل موديل، precision/recall/F1، منحنيات التدريب، تقسيم الداتا، ورسومات الـ EDA |

- **البورت:** `python run_dashboard.py --port 8080` (وبيطبع اللينك الجديد).
- **التوثيق التفاعلي:** `/api/docs` — نفس الـ API اللي الشاشات بتستخدمه.
- **مفيش أي حاجة من الإنترنت:** الخط (Noto Sans Arabic) والـ CSS والـ JS كلهم في `app/static/`، والـ PNG بتاعت التقارير بتتقدم من نفس السيرفر.
- **التحميل:** الموديل بيتحمّل مرة واحدة عند التشغيل (ثواني)، بعدها الاستدلال 7–10 ms للصورة على CPU لابتوب. الكاميرا المباشرة بتقصّر المعدل لو الجهاز بطيء بدل ما تتراكم الفريمات.
- **الكاميرا محتاجة `localhost` أو HTTPS** — ده شرط المتصفح نفسه، مش إعداد في اللوحة.
- **الموديل مصنّف مش كاشف:** في وضع الكاميرا بيقول نوع اللي جوه المربع الأوسط، ومش بيرسم بوكس حوالين كل جسم. الشاشة مكتوب فيها ده بالنص.
- **فرق بسيط في الرقم:** التقرير (81.5%) اتحسب على كاش 192px (تحجيم مرتين + JPEG)، واللوحة بتغذّي الصورة الأصلية مرة واحدة. نفس الموديل على نفس الـ 713 صورة من مسار اللوحة بيطلع 82.2%. نفس الأوزان، اختلاف إعادة تحجيم بس، ومسار اللوحة أقرب لصور الكاميرا الحقيقية.

هيكل الطبقات: الويب (`app/main.py`) بيتكلم مع `app/services/` بس، والـ services بتستخدم `aquavance.inference` الموجود أصلاً — يعني نفس المعالجة اللي النوتبوك بيستخدمها، مش نسخة تانية.
