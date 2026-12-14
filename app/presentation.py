"""Arabic presentation layer: labels, confidence bands and figure captions.

The interface is Arabic and right-to-left, so every string the user sees is
declared here instead of being scattered through templates.  Keeping it in one
module means the class list can change in ``configs/default.yaml`` and only
this file needs new labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

#: Arabic names of the three target classes.
CLASS_LABELS_AR: Dict[str, str] = {
    "plastic": "بلاستيك",
    "paper": "ورق",
    "other": "غير ذلك",
}

#: One-line description of what belongs to each class.
CLASS_NOTES_AR: Dict[str, str] = {
    "plastic": "زجاجات وأكياس وأغلفة بلاستيك",
    "paper": "ورق وكارتون",
    "other": "معادن وزجاج وبواقي طعام ونباتات ونسيج",
}

#: Arabic names for the three models of the comparison.
MODEL_LABELS_AR: Dict[str, str] = {
    "MobileNetV3-Small transfer (128px)": "MobileNetV3-Small — نقل تعلّم (128px)",
    "CNN from scratch (64px)": "CNN من الصفر (64px)",
    "Logistic Regression (32px)": "Logistic Regression (32px)",
}

#: Short Arabic names for the confusion-matrix tabs.
CONFUSION_FIGURES: Tuple[Tuple[str, str, str], ...] = (
    ("transfer", "MobileNetV3-Small", "06_confusion_transfer.png"),
    ("cnn", "CNN من الصفر", "06_confusion_cnn.png"),
    ("logreg", "Logistic Regression", "06_confusion_logreg.png"),
)


@dataclass(frozen=True)
class FigureSpec:
    """One figure of the results screen."""

    filename: str
    title_ar: str
    note_ar: str


@dataclass(frozen=True)
class FigureGroup:
    """A titled group of figures (one section of the results screen)."""

    title_ar: str
    note_ar: str
    figures: Tuple[FigureSpec, ...]


#: Figures produced by the notebook, in the order the results screen shows them.
FIGURE_GROUPS: Tuple[FigureGroup, ...] = (
    FigureGroup(
        title_ar="تحليل البيانات (EDA)",
        note_ar="توزيع الأصناف، عيّنات من كل صنف، ومقاسات الصور قبل أي تدريب.",
        figures=(
            FigureSpec("01_class_distribution.png", "توزيع الأصناف", "عدد الصور في كل صنف، وكيف تتجمّع أصناف الداتا الأصلية التسعة في التلاتة."),
            FigureSpec("02_sample_grid.png", "عيّنات من الداتا", "صور حقيقية من كل صنف زي ما هي قبل أي معالجة."),
            FigureSpec("03_image_statistics.png", "إحصائيات الصور", "مقاسات الصور وتوزيع الإضاءة، وده اللي حدّدنا على أساسه مقاس 128px."),
            FigureSpec("04_augmentations.png", "التحسين (Augmentation)", "نفس الصورة بعد التحسينات العشوائية اللي بتتطبق على الـ train بس."),
        ),
    ),
    FigureGroup(
        title_ar="التدريب والتقييم",
        note_ar="منحنيات التدريب، ومقارنة الموديلات، وأداء كل صنف على الـ test.",
        figures=(
            FigureSpec("05_training_curves.png", "منحنيات التدريب", "الخسارة والدقة لكل epoch للموديلات التلاتة."),
            FigureSpec("07_per_class_f1.png", "F1 لكل صنف", "أضعف صنف هو البلاستيك، وده متوقع لأن البلاستيك الشفاف بيتلخبط مع «غير ذلك»."),
            FigureSpec("08_model_comparison.png", "مقارنة الموديلات", "الفارق بين نقل التعلّم والتدريب من الصفر على نفس التقسيم."),
        ),
    ),
)


def class_label(class_name: str) -> str:
    """Return the Arabic label of ``class_name`` (falls back to the raw name)."""
    return CLASS_LABELS_AR.get(class_name, class_name)


def class_note(class_name: str) -> str:
    """Return the one-line Arabic description of ``class_name``."""
    return CLASS_NOTES_AR.get(class_name, "")


def model_label(model_name: str) -> str:
    """Return the Arabic label of a comparison model name."""
    return MODEL_LABELS_AR.get(model_name, model_name)


def confidence_band(confidence: float) -> Tuple[str, str]:
    """Map a probability onto a three-level qualitative band.

    Returns ``(key, label_ar)`` where ``key`` is ``high`` / ``medium`` /
    ``low``.  The boat controller can use the same thresholds to route
    uncertain frames to the "other" bin instead of guessing.
    """
    if confidence >= 0.80:
        return "high", "ثقة عالية"
    if confidence >= 0.60:
        return "medium", "ثقة متوسطة"
    return "low", "ثقة منخفضة"


def sorted_scores(probabilities: Dict[str, float]) -> List[Tuple[str, float]]:
    """Return ``(class, probability)`` pairs ordered high to low."""
    return sorted(probabilities.items(), key=lambda item: item[1], reverse=True)


def percent(value: float, digits: int = 1) -> str:
    """Format ``0.8148`` as ``81.5%``."""
    return f"{value * 100:.{digits}f}%"


def thousands(value: int | float) -> str:
    """Format ``1520931`` as ``1,520,931``."""
    return f"{int(value):,}"


def duration(seconds: float) -> str:
    """Format a duration in seconds the way the report reads it."""
    if seconds < 60:
        return f"{seconds:.0f} ثانية"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)} دقيقة {rest:.0f} ثانية"
