import numpy as np
from backend.app.height.height_estimator import HeightEstimator

def test_height_estimator_init():
    estimator = HeightEstimator()
    assert estimator.camera_height == 200.0
    assert estimator.pitch_deg == 15.0
    assert estimator.focal_length == 800.0

def test_height_estimation_bounds():
    estimator = HeightEstimator()
    frame_shape = (480, 640, 3)
    
    # Bbox: [x1, y1, x2, y2]
    # Person occupying half the frame height
    bbox = [100, 120, 200, 360]
    
    res = estimator.estimate_height(bbox, frame_shape)
    assert "height_cm" in res
    # Should fall within realistic human heights
    assert 130 <= res["height_cm"] <= 210
    
    # Empty bbox case
    res_empty = estimator.estimate_height([], frame_shape)
    assert res_empty["height_cm"] == 170
