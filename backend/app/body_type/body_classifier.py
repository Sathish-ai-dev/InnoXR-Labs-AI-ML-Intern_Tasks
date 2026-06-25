"""
Body-type classifier using foreground density row-profile analysis.

Method
------
Rather than relying on a neural network (which requires task-specific training
data) or on Canny edge detection (which is noisy on real CCTV/photo images),
we analyse the *horizontal extent of the person's silhouette* at three
anatomically significant vertical zones:

  1. **Shoulder zone** (rows 8–28 % of height)
  2. **Waist zone**    (rows 35–55 % of height)
  3. **Hip zone**      (rows 55–78 % of height)

For each zone we:
  a. Convert the crop to greyscale and apply Otsu thresholding.
  b. Compute per-row foreground-pixel span (rightmost – leftmost foreground col).
  c. Average the spans across all rows in the zone → a single width estimate.

We then compute:
  * *Bounding-box aspect ratio* (width / height)
  * *Fill ratio*  — fraction of non-background pixels in the torso region
  * *Torso width profile* — edge-detected horizontal extent in the shoulder band
  * *Shape index*:
        shape = (shoulder_w + hip_w) / (2 × waist_w)
        ≈ 1  → cylindrical (Slim / Average)
        > 1  → wide at top and bottom (Athletic shoulder-V or Heavy)
        < 1  → narrow torso (Slim)

These four normalised features are combined with tuned weights into a single
*width score* that maps to:

  | score        | class    |
  |-------------|----------|
  | < 0.30      | Slim     |
  | 0.30 – 0.47 | Average  |
  | 0.47 – 0.63 | Athletic |
  | ≥ 0.63      | Heavy    |
"""

import cv2
import numpy as np
from backend.config.config import logger


class BodyTypeClassifier:
    """Classifies body type from a YOLO person-crop image."""

    CLASSES = ["Slim", "Average", "Athletic", "Heavy"]

    # ──────────────────────────────────────────────────────────────────────
    #  Public API
    # ──────────────────────────────────────────────────────────────────────

    def classify(self, crop: np.ndarray) -> dict:
        if crop is None or crop.size == 0:
            return {"body_type": "Average"}
        try:
            return {"body_type": self._analyse(crop)}
        except Exception as exc:
            logger.error(f"Body type classification error: {exc}")
            h, w = crop.shape[:2]
            ar = w / max(h, 1)
            if ar < 0.30:
                return {"body_type": "Slim"}
            elif ar > 0.52:
                return {"body_type": "Heavy"}
            return {"body_type": "Average"}

    # ──────────────────────────────────────────────────────────────────────
    #  Internal analysis pipeline
    # ──────────────────────────────────────────────────────────────────────

    def _analyse(self, crop: np.ndarray) -> str:
        h, w = crop.shape[:2]

        # ── Feature 1: Bounding-box aspect ratio ──────────────────────────
        ar = w / max(h, 1)

        # Hard overrides for extreme aspect ratios (unambiguous cases)
        if ar < 0.27:
            return "Slim"
        if ar > 0.62:
            return "Heavy"

        # ── Build foreground mask once (reused by multiple features) ──────
        gray    = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, fg   = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # ── Feature 2: Upper-body fill ratio ──────────────────────────────
        fill_ratio = self._foreground_fill(fg, h, w)

        # ── Feature 3: Density row-profile (shoulder / waist / hip) ───────
        shoulder_w = self._zone_width(fg, h, w, 0.08, 0.28)
        waist_w    = self._zone_width(fg, h, w, 0.35, 0.55)
        hip_w      = self._zone_width(fg, h, w, 0.55, 0.78)

        # Shape index: values > 1 indicate wider top+bottom vs waist
        shape_index = (shoulder_w + hip_w) / (2.0 * max(waist_w, 1.0))
        # Normalise: 0 = very slim, 1 = very heavy
        shape_norm  = self._norm(shape_index, 0.70, 1.40)

        # ── Feature 4: Torso width via Sobel edges ─────────────────────────
        torso_width_ratio = self._torso_width_profile(crop, h, w)

        # ── Combine into a single "width score" ────────────────────────────
        score = (
            0.35 * self._norm(ar, 0.27, 0.62)
            + 0.25 * fill_ratio
            + 0.25 * shape_norm
            + 0.15 * torso_width_ratio
        )

        logger.debug(
            f"BodyType: ar={ar:.3f} fill={fill_ratio:.3f} shape={shape_index:.3f} "
            f"torso={torso_width_ratio:.3f} → score={score:.3f}"
        )

        # ── Map score to class ─────────────────────────────────────────────
        if score < 0.30:
            return "Slim"
        elif score < 0.47:
            return "Average"
        elif score < 0.63:
            return "Athletic"
        else:
            return "Heavy"

    # ──────────────────────────────────────────────────────────────────────
    #  Helpers
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _foreground_fill(fg: np.ndarray, h: int, w: int) -> float:
        """Fraction of non-background pixels in the upper/middle torso zone."""
        y0, y1 = int(h * 0.10), int(h * 0.70)
        x0, x1 = int(w * 0.05), int(w * 0.95)
        region = fg[y0:y1, x0:x1]
        if region.size == 0:
            return 0.5
        fill = np.count_nonzero(region) / max(region.size, 1)
        return float(np.clip(fill, 0.20, 0.90))

    @staticmethod
    def _zone_width(
        fg: np.ndarray, h: int, w: int, row_start: float, row_end: float
    ) -> float:
        """
        Average horizontal foreground span (pixels) over the given row band.
        """
        y0 = int(h * row_start)
        y1 = int(h * row_end)
        zone = fg[y0:y1, :]
        if zone.size == 0:
            return float(w * 0.4)

        spans = []
        for row in zone:
            cols = np.where(row > 0)[0]
            if len(cols) >= 2:
                spans.append(float(cols[-1] - cols[0]))

        return float(np.mean(spans)) if spans else float(w * 0.35)

    @staticmethod
    def _torso_width_profile(crop: np.ndarray, h: int, w: int) -> float:
        """Normalised average torso width from Sobel edge detection."""
        y0, y1 = int(h * 0.15), int(h * 0.55)
        region = crop[y0:y1, :, :]
        if region.size == 0:
            return 0.5

        gray  = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        edges = np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))

        widths = []
        for row in edges:
            nonzero = np.where(row > row.mean() * 0.5)[0]
            if len(nonzero) >= 2:
                widths.append((nonzero[-1] - nonzero[0]) / max(w, 1))

        return float(np.clip(np.mean(widths), 0.0, 1.0)) if widths else 0.5

    @staticmethod
    def _norm(value: float, lo: float, hi: float) -> float:
        """Linear normalisation to [0, 1] given range [lo, hi]."""
        if hi == lo:
            return 0.5
        return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))
