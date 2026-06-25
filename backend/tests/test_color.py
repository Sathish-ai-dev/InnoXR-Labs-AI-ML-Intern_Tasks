import numpy as np
from backend.app.color.color_detector import DressColorDetector


detector = DressColorDetector()


def test_color_detector_empty():
    res = detector.detect_color(None)
    assert res["dress_color"] == "Unknown"
    assert res["confidence"] == 0


def test_color_detector_red():
    # Bright red BGR: (0, 0, 220)
    img = np.full((100, 100, 3), 0, dtype=np.uint8)
    img[:, :, 2] = 220  # R channel
    res = detector.detect_color(img)
    assert res["dress_color"] == "Red"


def test_color_detector_blue():
    # Medium blue BGR: (200, 80, 20) → HSV H≈210°/2=105, S≈high, V≈medium
    img = np.zeros((200, 100, 3), dtype=np.uint8)
    img[:, :] = [200, 80, 20]  # BGR
    res = detector.detect_color(img)
    assert res["dress_color"] in ("Blue", "Navy")


def test_color_detector_navy():
    # Dark navy blue BGR ≈ (100, 40, 20) → low V → Navy
    img = np.zeros((200, 100, 3), dtype=np.uint8)
    img[:, :] = [100, 40, 20]  # BGR dark blue
    res = detector.detect_color(img)
    assert res["dress_color"] in ("Navy", "Blue", "Black")


def test_color_detector_returns_string():
    img = np.full((200, 100, 3), 128, dtype=np.uint8)
    res = detector.detect_color(img)
    assert isinstance(res["dress_color"], str)
    assert res["dress_color"] in (
        "Black", "White", "Gray", "Red", "Orange", "Yellow",
        "Green", "Blue", "Navy", "Purple", "Pink", "Brown", "Unknown"
    )
