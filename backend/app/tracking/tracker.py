import numpy as np
from backend.config.config import settings, logger

class IoUTracker:
    """A lightweight IoU tracker for tracking person detections frame-by-frame."""
    def __init__(self, max_lost: int = 30, iou_threshold: float = 0.3):
        self.max_lost = max_lost
        self.iou_threshold = iou_threshold
        self.next_id = 1
        self.tracks = {}  # id -> {"bbox": [x1, y1, x2, y2], "lost_count": 0}

    @staticmethod
    def _compute_iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box2[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        if union <= 0:
            return 0.0
        return intersection / union

    def update(self, detections: list) -> list:
        """
        Updates the tracker with new detections.
        detections: list of dicts with {"bbox": [x1, y1, x2, y2], "confidence": ...}
        Returns: list of detections with "track_id" added.
        """
        tracked_detections = []
        if not detections:
            # Mark all tracks as lost
            for tid in list(self.tracks.keys()):
                self.tracks[tid]["lost_count"] += 1
                if self.tracks[tid]["lost_count"] > self.max_lost:
                    del self.tracks[tid]
            return tracked_detections

        # Prepare matched lists
        det_indices = list(range(len(detections)))
        track_ids = list(self.tracks.keys())

        # Compute IoU matrix
        iou_matrix = {}
        for d_idx in det_indices:
            bbox_d = detections[d_idx]["bbox"]
            for tid in track_ids:
                bbox_t = self.tracks[tid]["bbox"]
                iou_matrix[(d_idx, tid)] = self._compute_iou(bbox_d, bbox_t)

        matched_detections = set()
        matched_tracks = set()

        # Greedy matching based on max IoU
        sorted_matches = sorted(iou_matrix.items(), key=lambda x: x[1], reverse=True)
        for (d_idx, tid), iou in sorted_matches:
            if iou < self.iou_threshold:
                break
            if d_idx in matched_detections or tid in matched_tracks:
                continue

            matched_detections.add(d_idx)
            matched_tracks.add(tid)

            # Update track
            self.tracks[tid]["bbox"] = detections[d_idx]["bbox"]
            self.tracks[tid]["lost_count"] = 0
            
            det_info = detections[d_idx].copy()
            det_info["track_id"] = tid
            tracked_detections.append(det_info)

        # Unmatched detections: create new tracks
        for d_idx in det_indices:
            if d_idx not in matched_detections:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    "bbox": detections[d_idx]["bbox"],
                    "lost_count": 0
                }
                det_info = detections[d_idx].copy()
                det_info["track_id"] = tid
                tracked_detections.append(det_info)

        # Unmatched tracks: increment lost count
        for tid in track_ids:
            if tid not in matched_tracks:
                self.tracks[tid]["lost_count"] += 1
                if self.tracks[tid]["lost_count"] > self.max_lost:
                    del self.tracks[tid]

        return tracked_detections

class PersonTracker:
    def __init__(self):
        self.tracker = IoUTracker()
        logger.info("PersonTracker (IoU Tracker) initialized.")

    def track(self, detections: list, frame: np.ndarray = None) -> list:
        """
        Accepts raw detections and assigns tracking IDs.
        """
        # We run the internal IoUTracker
        return self.tracker.update(detections)
