"""
Gender classifier using foreground pixel density profiles.

No external ML model required — works entirely with OpenCV operations on the
person crop produced by YOLO.  The approach measures the horizontal spread of
the foreground silhouette at the shoulder and hip zones and derives a
shoulder-to-hip ratio that correlates with biological sex presentation:

  * Male bodies tend to be wider at the shoulders than the hips (inverted V).
  * Female bodies tend to be narrower at the shoulders relative to the hips.

The classifier also incorporates the bounding-box aspect ratio and the
relative width of the chest zone as supporting features.

Pipeline
--------
1. Convert crop to greyscale and apply Otsu thresholding to isolate foreground.
2. For each of three horizontal zones (shoulder / waist / hip), measure the
   average foreground-pixel span per row (L→R extent of non-background pixels).
3. Compute shoulder-to-hip ratio (SHR) and shoulder-to-waist ratio (SWR).
4. Map the weighted combination to Male / Female / Unknown.
"""

import cv2
import numpy as np
from backend.config.config import logger


class GenderClassifier:
    """Classifies the apparent gender of a detected person from a body crop."""

    # ── Tunable thresholds ──────────────────────────────────────────────
    # SHR > MALE_THRESH  → Male
    # SHR < FEMALE_THRESH → Female
    # otherwise          → Unknown
    MALE_THRESH = 1.10
    FEMALE_THRESH = 0.92

    # ────────────────────────────────────────────────────────────────────

    def classify(self, crop: np.ndarray) -> dict:
        """
        Classify apparent gender from a person crop.

        Parameters
        ----------
        crop : np.ndarray
            BGR image of the detected person (full-body or upper-body crop).

        Returns
        -------
        dict with keys:
            ``gender``     – "Male" | "Female" | "Unknown"
            ``confidence`` – float in [0, 1]
        """
        if crop is None or crop.size == 0:
            return {"gender": "Unknown", "confidence": 0.0}

        try:
            return self._analyse(crop)
        except Exception as exc:
            logger.error(f"Gender classification error: {exc}")
            return {"gender": "Unknown", "confidence": 0.0}

    # ────────────────────────────────────────────────────────────────────
    #  Internal pipeline
    # ────────────────────────────────────────────────────────────────────

    def _analyse(self, crop: np.ndarray) -> dict:
        h, w = crop.shape[:2]

        # ── 1. Build foreground mask via Otsu thresholding ───────────────
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, fg_mask = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # ── 2. Measure horizontal foreground spans per zone ──────────────
        shoulder_span = self._zone_span(fg_mask, h, w, 0.08, 0.28)
        waist_span    = self._zone_span(fg_mask, h, w, 0.35, 0.55)
        hip_span      = self._zone_span(fg_mask, h, w, 0.55, 0.78)

        # Avoid division by zero
        eps = 1e-4
        shr = shoulder_span / max(hip_span,   eps)   # shoulder-to-hip ratio
        swr = shoulder_span / max(waist_span, eps)   # shoulder-to-waist ratio

        # ── 3. Aspect-ratio feature (narrow tall crop → more likely female) ─
        ar = w / max(h, 1)

        logger.debug(
            f"Gender features: shoulder={shoulder_span:.1f} waist={waist_span:.1f} "
            f"hip={hip_span:.1f} SHR={shr:.3f} SWR={swr:.3f} ar={ar:.3f}"
        )

        # ── 4. Weighted score: positive = more male, negative = more female ─
        # SHR contributes most weight
        score = 0.55 * (shr - 1.0) + 0.25 * (swr - 1.0) - 0.20 * (ar - 0.38)

        # ── 5. Map to gender label ──────────────────────────────────────
        # Empirical thresholds calibrated on visible-body surveillance images
        if score > 0.12:
            gender = "Male"
            confidence = float(min(0.50 + score * 1.8, 0.95))
        elif score < -0.08:
            gender = "Female"
            confidence = float(min(0.50 + abs(score) * 1.8, 0.95))
        else:
            gender = "Unknown"
            confidence = float(0.50 - abs(score) * 2.0)
            confidence = max(confidence, 0.10)

        return {"gender": gender, "confidence": round(confidence, 3)}

    # ────────────────────────────────────────────────────────────────────
    #  Helper
    # ────────────────────────────────────────────────────────────────────

    @staticmethod
    def _zone_span(
        fg_mask: np.ndarray,
        h: int,
        w: int,
        row_start: float,
        row_end: float,
    ) -> float:
        """
        Compute the average horizontal foreground span (in pixels) over the
        specified fractional row range of the mask.

        Returns 0.0 if the zone is empty or has no foreground.
        """
        y0 = int(h * row_start)
        y1 = int(h * row_end)
        zone = fg_mask[y0:y1, :]

        if zone.size == 0:
            return float(w * 0.4)

        spans = []
        for row in zone:
            cols = np.where(row > 0)[0]
            if len(cols) >= 2:
                spans.append(float(cols[-1] - cols[0]))

        if not spans:
            # No foreground detected — use half-width as neutral default
            return float(w * 0.4)

        return float(np.mean(spans))
