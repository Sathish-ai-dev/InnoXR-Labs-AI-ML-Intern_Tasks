import numpy as np
from backend.app.gender.gender_classifier import GenderClassifier


clf = GenderClassifier()


def _make_crop(width: int, height: int, shoulder_pct: float = 0.5, hip_pct: float = 0.5) -> np.ndarray:
    """
    Creates a synthetic person crop with controllable shoulder and hip widths.

    The crop has a dark background with a lighter foreground "body" silhouette.
    `shoulder_pct` and `hip_pct` control how wide the body is at the
    shoulder zone (rows 8-28%) and hip zone (rows 55-78%) respectively,
    expressed as a fraction of the image width.
    """
    crop = np.full((height, width, 3), 30, dtype=np.uint8)  # dark background

    # Draw body regions with varying widths
    body_color = (180, 170, 160)  # lighter foreground

    for y in range(height):
        frac = y / max(height, 1)

        if frac < 0.08:
            # head region - narrow
            body_w = int(width * 0.25)
        elif frac < 0.28:
            # shoulder region
            body_w = int(width * shoulder_pct)
        elif frac < 0.55:
            # waist region - interpolate between shoulder and hip
            t = (frac - 0.28) / 0.27
            body_w = int(width * (shoulder_pct * (1 - t) + hip_pct * t * 0.85))
        elif frac < 0.78:
            # hip region
            body_w = int(width * hip_pct)
        else:
            # legs - slightly narrower than hip
            body_w = int(width * hip_pct * 0.7)

        x_start = max(0, (width - body_w) // 2)
        x_end = min(width, x_start + body_w)
        crop[y, x_start:x_end] = body_color

    return crop


def test_gender_classifier_empty():
    """Empty or None crop should return Unknown."""
    res = clf.classify(None)
    assert res["gender"] == "Unknown"

    res = clf.classify(np.array([]))
    assert res["gender"] == "Unknown"


def test_gender_male_wide_shoulders():
    """Wide shoulders + narrow hips → Male."""
    # shoulder_pct=0.8, hip_pct=0.45 → SHR ≈ 1.78 → Male
    crop = _make_crop(120, 300, shoulder_pct=0.8, hip_pct=0.45)
    res = clf.classify(crop)
    assert res["gender"] == "Male", f"Expected Male, got {res}"


def test_gender_female_narrow_shoulders():
    """Narrow shoulders + wide hips → Female."""
    # shoulder_pct=0.4, hip_pct=0.65 → SHR ≈ 0.62 → Female
    crop = _make_crop(120, 300, shoulder_pct=0.4, hip_pct=0.65)
    res = clf.classify(crop)
    assert res["gender"] == "Female", f"Expected Female, got {res}"


def test_gender_has_confidence():
    """Result should always contain a float confidence."""
    crop = _make_crop(100, 250, shoulder_pct=0.6, hip_pct=0.55)
    res = clf.classify(crop)
    assert "confidence" in res
    assert isinstance(res["confidence"], float)
    assert 0.0 <= res["confidence"] <= 1.0
