import cv2
import datetime
import numpy as np
from backend.config.config import settings, logger
from backend.app.detection.detector import PersonDetector
from backend.app.tracking.tracker import PersonTracker
from backend.app.reid.osnet import ReIDEmbedder
from backend.app.color.color_detector import DressColorDetector
from backend.app.body_type.body_classifier import BodyTypeClassifier
from backend.app.height.height_estimator import HeightEstimator
from backend.app.gender.gender_classifier import GenderClassifier
from backend.app.database.database import (
    get_similar_person,
    create_or_update_person,
    save_embedding,
    add_tracking_event,
    list_all_persons
)

class PersonAnalysisPipeline:
    def __init__(self):
        self.detector = PersonDetector()
        self.tracker = PersonTracker()
        self.reid_embedder = ReIDEmbedder()
        self.color_detector = DressColorDetector()
        self.body_classifier = BodyTypeClassifier()
        self.height_estimator = HeightEstimator()
        self.gender_classifier = GenderClassifier()

        # Maps active track_id -> database person_id to maintain consistency
        self.track_to_person_map = {}
        logger.info("PersonAnalysisPipeline successfully initialized.")

    async def _generate_new_person_id(self) -> str:
        """Generates the next sequential Person ID (e.g., P001, P002)."""
        existing = await list_all_persons()
        count = len(existing)
        return f"P{count + 1:03d}"

    async def process_frame(
        self,
        frame: np.ndarray,
        camera_id: str = "webcam",
        draw_annotations: bool = True,
    ) -> tuple:
        """
        Processes a single frame: detects, tracks, re-identifies, estimates
        attributes (colour, body type, height, gender), updates the database,
        and optionally draws annotations.

        Returns
        -------
        (metadata_list, annotated_frame)
        """
        if frame is None or frame.size == 0:
            return [], frame

        annotated_frame = frame.copy() if draw_annotations else frame
        metadata_list = []

        # ── Step 1: Detect persons ────────────────────────────────────────
        detections = self.detector.detect(frame)

        # ── Step 2: Track persons ─────────────────────────────────────────
        tracked_detections = self.tracker.track(detections, frame)

        # ── Step 3: Analyse each tracked person ───────────────────────────
        for det in tracked_detections:
            bbox = det["bbox"]
            track_id = det["track_id"]
            x1, y1, x2, y2 = bbox

            # Clamp to frame bounds
            fh, fw = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw, x2), min(fh, y2)

            if (x2 - x1) <= 0 or (y2 - y1) <= 0:
                continue

            person_crop = frame[y1:y2, x1:x2]

            # ── ReID & Identity Resolution ────────────────────────────────
            person_id = self.track_to_person_map.get(track_id)
            is_reidentified = True

            if not person_id:
                embedding = self.reid_embedder.extract_features(person_crop)
                matched_id = await get_similar_person(
                    embedding, threshold=settings.REID_THRESHOLD
                )

                if matched_id:
                    person_id = matched_id
                    is_reidentified = True
                else:
                    person_id = await self._generate_new_person_id()
                    is_reidentified = False
                    await save_embedding(person_id, embedding)

                self.track_to_person_map[track_id] = person_id

            # ── Extract dynamic attributes ────────────────────────────────
            color_res  = self.color_detector.detect_color(person_crop)
            dress_color = color_res["dress_color"]

            body_res  = self.body_classifier.classify(person_crop)
            body_type = body_res["body_type"]

            height_res = self.height_estimator.estimate_height(bbox, frame.shape)
            height_cm  = height_res["height_cm"]

            gender_res = self.gender_classifier.classify(person_crop)
            gender     = gender_res["gender"]

            # ── Persist to database ───────────────────────────────────────
            await create_or_update_person(
                person_id, dress_color, body_type, height_cm, gender
            )
            await add_tracking_event(person_id, camera_id)

            metadata = {
                "bbox": [x1, y1, x2, y2],
                "track_id": track_id,
                "person_id": person_id,
                "dress_color": dress_color,
                "body_type": body_type,
                "height_cm": height_cm,
                "gender": gender,
                "is_reidentified": is_reidentified,
                "timestamp": datetime.datetime.utcnow().isoformat(),
            }
            metadata_list.append(metadata)

            # ── Draw annotations ──────────────────────────────────────────
            if draw_annotations:
                # Cyan for re-identified, magenta for new
                color = (255, 255, 0) if is_reidentified else (255, 0, 255)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

                gender_icon = "♂" if gender == "Male" else ("♀" if gender == "Female" else "?")
                label_lines = [
                    f"ID: {person_id} ({'Seen' if is_reidentified else 'New'})",
                    f"Color: {dress_color}",
                    f"Type: {body_type}  Gender: {gender_icon}",
                    f"Height: {height_cm} cm",
                ]

                y_offset = y1 - 10 if y1 - 80 > 0 else y1 + 20
                for line in label_lines:
                    cv2.putText(
                        annotated_frame,
                        line,
                        (x1, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                        cv2.LINE_AA,
                    )
                    y_offset += 18

        return metadata_list, annotated_frame
