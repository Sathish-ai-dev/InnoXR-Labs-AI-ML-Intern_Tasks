import math
import numpy as np
from backend.config.config import settings, logger

class HeightEstimator:
    """Estimates approximate person height using camera calibration parameters."""
    def __init__(self):
        # Load parameters from settings
        self.camera_height = settings.CAMERA_HEIGHT_CM
        self.pitch_deg = settings.CAMERA_PITCH_DEG
        self.focal_length = settings.CAMERA_FOCAL_LENGTH_PX
        logger.info(f"HeightEstimator initialized. Camera Height: {self.camera_height}cm, Pitch: {self.pitch_deg}°, Focal Length: {self.focal_length}px")

    def estimate_height(self, bbox: list, frame_shape: tuple) -> dict:
        """
        Estimates the height of a person in cm.
        bbox: [x1, y1, x2, y2]
        frame_shape: (height, width, channels)
        """
        if not bbox or len(bbox) < 4:
            return {"height_cm": 170}

        try:
            frame_h, frame_w = frame_shape[:2]
            x1, y1, x2, y2 = bbox
            bbox_h_px = y2 - y1

            # Optical center (principal point)
            cy = frame_h / 2.0
            cx = frame_w / 2.0

            # Convert pitch angle to radians
            pitch_rad = math.radians(self.pitch_deg)

            # Bottom of bbox (feet on ground)
            y_bot = y2
            # Top of bbox (head)
            y_top = y1

            # Angle relative to camera optical axis
            alpha_bot = math.atan((y_bot - cy) / self.focal_length)
            alpha_top = math.atan((y_top - cy) / self.focal_length)

            # Angle from ground/horizontal plane
            phi_bot = pitch_rad + alpha_bot
            phi_top = pitch_rad + alpha_top

            # Avoid division by zero if camera is looking straight/up or values are out of bounds
            if phi_bot > 0.05:  # feet must be below horizontal line of sight
                # Distance to person along ground plane
                distance = self.camera_height / math.tan(phi_bot)
                
                # Height of person
                # height = camera_height - distance * tan(phi_top)
                height_est = self.camera_height - (distance * math.tan(phi_top))
                
                # Filter out outlier estimations
                if 120 <= height_est <= 220:
                    return {"height_cm": int(round(height_est))}

            # Fallback: Reference scaling based on pixel height
            # If a person is close, they occupy more pixels.
            # Assuming a standard height of 170cm occupies 80% of frame at 2 meters,
            # we can use a heuristic mapping:
            normalized_h = bbox_h_px / frame_h
            # Heuristic scale: mapping normalized height [0.1, 0.9] to [150, 185] cm
            height_est = 150 + (normalized_h * 40)
            height_est = np.clip(height_est, 140, 195)
            
            return {"height_cm": int(round(height_est))}

        except Exception as e:
            logger.error(f"Error estimating height: {e}")
            return {"height_cm": 172}
