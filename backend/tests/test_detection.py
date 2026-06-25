import numpy as np
from backend.app.detection.detector import PersonDetector

def test_person_detector_init():
    detector = PersonDetector()
    assert detector is not None
    assert hasattr(detector, "detect")

def test_person_detector_mock_mode():
    detector = PersonDetector()
    detector.mock_mode = True
    
    # Send a tiny image - should return no detections
    tiny_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = detector.detect(tiny_frame)
    assert len(detections) == 0

    # Send a larger image - should return a simulated box in the center
    large_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(large_frame)
    assert len(detections) == 1
    assert detections[0]["class"] == "person"
    assert detections[0]["confidence"] > 0.5
    assert len(detections[0]["bbox"]) == 4
