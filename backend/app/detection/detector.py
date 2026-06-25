import numpy as np
from backend.config.config import settings, logger

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False
    logger.warning("ultralytics package not installed. YOLO detector will run in mock mode.")

class PersonDetector:
    def __init__(self, model_name: str = "yolo11n.pt"):
        self.model_name = model_name
        self.model = None
        self.mock_mode = settings.MOCK_INFERENCE or not HAS_YOLO
        
        if not self.mock_mode:
            try:
                # Attempts to load YOLO
                self.model = YOLO(self.model_name)
                logger.info(f"YOLO detector initialized with {self.model_name}")
            except Exception as e:
                logger.error(f"Failed to load YOLO model {self.model_name}: {e}. Switching to mock mode.")
                self.mock_mode = True

    def detect(self, frame: np.ndarray, confidence_threshold: float = 0.5) -> list:
        """
        Detects persons in a frame.
        Returns a list of dicts:
        [
            {
                "bbox": [x1, y1, x2, y2],
                "confidence": float,
                "class": "person"
            }
        ]
        """
        if self.mock_mode:
            return self._mock_detect(frame)

        # Standard YOLO detection
        results = self.model(frame, verbose=False)
        detections = []
        
        if not results:
            return detections
            
        result = results[0]
        boxes = result.boxes
        
        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            
            # class 0 is usually 'person' in COCO dataset
            if cls_id == 0 and conf >= confidence_threshold:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                detections.append({
                    "bbox": [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])],
                    "confidence": conf,
                    "class": "person"
                })
                
        return detections

    def _mock_detect(self, frame: np.ndarray) -> list:
        """Simulates detections for development/testing without loading weights."""
        h, w = frame.shape[:2]
        # Draw a simulated person bounding box in the center if frame is large enough
        if w > 200 and h > 200:
            return [
                {
                    "bbox": [int(w * 0.35), int(h * 0.2), int(w * 0.65), int(h * 0.9)],
                    "confidence": 0.95,
                    "class": "person"
                }
            ]
        return []
