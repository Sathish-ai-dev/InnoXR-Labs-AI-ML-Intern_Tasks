import cv2
import numpy as np
from backend.app.body_type.body_classifier import BodyTypeClassifier


def _make_crop(width: int, height: int) -> np.ndarray:
    """Creates a solid-colour rectangle simulating a person crop."""
    return np.full((height, width, 3), 120, dtype=np.uint8)


clf = BodyTypeClassifier()


def test_slim_narrow_crop():
    # ar = 48/240 = 0.20  →  hard-override → Slim
    crop = _make_crop(48, 240)
    result = clf.classify(crop)
    assert result["body_type"] == "Slim"


def test_heavy_wide_crop():
    # ar = 160/240 = 0.67  →  hard-override → Heavy
    crop = _make_crop(160, 240)
    result = clf.classify(crop)
    assert result["body_type"] == "Heavy"


def test_returns_valid_class():
    crop = _make_crop(100, 220)
    result = clf.classify(crop)
    assert result["body_type"] in ["Slim", "Average", "Athletic", "Heavy"]


def test_none_crop():
    result = clf.classify(None)
    assert result["body_type"] == "Average"
