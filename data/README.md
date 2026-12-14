# البيانات / Data

## 1. الداتا الأساسية: RealWaste

- المصدر: UCI Machine Learning Repository — <https://archive.ics.uci.edu/dataset/908/realwaste>
- الورقة العلمية: Single, Iranmanesh & Raad, *RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning*, Information 14(12):633, 2023 — <https://www.mdpi.com/2078-2489/14/12/633>
- الترخيص: **CC BY-NC-SA 4.0** — استخدام غير تجاري، مع ذكر المصدر، والمشاركة بنفس الترخيص. مقبول لمشروع تخرج/بحث، وممنوع استخدامه في منتج تجاري بدون تصريح.
- الحجم: 4,752 صورة JPEG بمقاس 524×524، تسعة أصناف مواد.
- التحميل: `python scripts/download_data.py` (مفيش تسجيل ولا حساب، والتشيك-سام متسجل في السكربت).

الأصناف الأصلية وعدد صور كل صنف:

| الصنف الأصلي | عدد الصور | الصنف عندنا |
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

إعادة التوزيع على 3 أصناف بتتعمل من `configs/default.yaml` في `data.source_map`، يعني تقدر تغيّر التقسيمة من غير ما تلمس كود.

## 2. صور الكاميرا بتاعتنا (سطح النيل)

RealWaste مصوّرة في منشأة إعادة تدوير على أرض صلبة، مش على سطح مياه. علشان الموديل يشتغل على القارب فعلاً، لازم صور من الكاميرا نفسها. حطها كده:

```
data/custom/
├── plastic/
├── paper/
└── other/
```

أقل حاجة معقولة: 150–200 صورة لكل صنف في ظروف إضاءة مختلفة (شمس مباشرة، ظل، مياه عاكسة)، وبعدها أعِد التقسيم والتقييم. لو خلطت الصور دي مع RealWaste، خلي شوية منها في الـ test بس عشان تقيس الأداء الحقيقي على الماء.

## 3. المجلدات اللي مش بتتحفظ في الجيت

`data/raw/` و `data/cache_192/` بيتولّدوا من السكربتات، ومش محتاجين يتحفظوا. لو هتشارك المشروع، شارك السكربتات مش الصور.
