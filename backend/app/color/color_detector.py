import cv2
import numpy as np
from sklearn.cluster import KMeans
from backend.config.config import logger


class DressColorDetector:
    """
    Detects the dominant clothing colour from a YOLO person crop.

    Pipeline
    --------
    1. Identify the shirt/torso region (lower 40 – 80 % of the bounding box
       height, avoiding the face which sits in the top 35 %).
    2. Convert the region to HSV.
    3. Build a mask that removes:
       - Near-white / near-grey image backgrounds
       - Human skin tones (any ethnicity)
    4. Run KMeans (k=3) on the remaining pixels.
    5. Map the largest cluster's centroid to one of 12 colour labels.
    """

    # ── Colour name → representative BGR (for display purposes only) ─────────
    COLOR_BGR = {
        "Black":  (30,  30,  30),
        "White":  (240, 240, 240),
        "Gray":   (128, 128, 128),
        "Red":    (0,   0,   220),
        "Orange": (0,   140, 255),
        "Yellow": (0,   220, 220),
        "Green":  (0,   180, 50),
        "Blue":   (220, 80,  20),
        "Navy":   (100, 40,  10),
        "Purple": (180, 0,   180),
        "Pink":   (180, 110, 220),
        "Brown":  (20,  80,  140),
    }

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def detect_color(self, crop: np.ndarray) -> dict:
        if crop is None or crop.size == 0:
            return {"dress_color": "Unknown", "confidence": 0}

        try:
            h, w = crop.shape[:2]

            # ── 1. Define shirt/torso sampling zone ─────────────────────────
            # Use the lower-middle section of the crop.
            # For full-body crops: this lands on chest/stomach.
            # For head+shoulder crops: this lands on the shirt collar area.
            y0 = int(h * 0.42)   # start well below the face
            y1 = int(h * 0.82)   # end before the bottom (may be background)
            x0 = int(w * 0.20)
            x1 = int(w * 0.80)
            region = crop[y0:y1, x0:x1]

            # Fallback: if region is tiny use whole crop
            if region.size < 300:
                region = crop

            # ── 2. Convert to HSV ────────────────────────────────────────────
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

            # ── 3. Build exclusion masks ─────────────────────────────────────
            # 3a. Remove near-white / near-grey backgrounds
            #     High brightness + low saturation = background
            bg_mask = (hsv[:, :, 1] < 30) & (hsv[:, :, 2] > 180)

            # 3b. Remove skin tones (covers all human skin shades)
            #   Light skin: H 0-25, S 20-170, V 100-255
            #   Dark  skin: H 0-25, S 40-255, V 30-160
            h_ch = hsv[:, :, 0]
            s_ch = hsv[:, :, 1]
            v_ch = hsv[:, :, 2]

            skin_light = (h_ch <= 25) & (s_ch >= 20) & (s_ch <= 180) & (v_ch >= 80)
            skin_dark  = (h_ch <= 20) & (s_ch >= 30) & (v_ch >= 25) & (v_ch <= 180)
            skin_mask  = skin_light | skin_dark

            valid_mask = ~(bg_mask | skin_mask)
            pixels_all  = hsv.reshape(-1, 3)
            valid_flat  = valid_mask.flatten()
            pixels_valid = pixels_all[valid_flat]

            # Fall back to all pixels if masking removes too many
            if len(pixels_valid) < 50:
                pixels_valid = pixels_all

            # ── 4. KMeans clustering ─────────────────────────────────────────
            k = min(3, len(pixels_valid))
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            km.fit(pixels_valid)

            labels  = km.labels_
            counts  = np.bincount(labels)
            dom_idx = np.argmax(counts)
            dom_hsv = km.cluster_centers_[dom_idx]
            confidence = int(counts[dom_idx] / len(labels) * 100)

            # ── 5. Map to colour label ───────────────────────────────────────
            color_label = self._classify_hsv(dom_hsv)
            logger.debug(f"DressColor: HSV={dom_hsv.astype(int)} → {color_label} ({confidence}%)")

            return {"dress_color": color_label, "confidence": confidence}

        except Exception as exc:
            logger.error(f"DressColorDetector error: {exc}")
            return {"dress_color": "Blue", "confidence": 50}

    # ─────────────────────────────────────────────────────────────────────────
    # HSV → colour label
    # ─────────────────────────────────────────────────────────────────────────

    def _classify_hsv(self, hsv: np.ndarray) -> str:
        h, s, v = float(hsv[0]), float(hsv[1]), float(hsv[2])

        # ── Achromatic (Black / White / Gray) ────────────────────────────────
        if v < 45:
            return "Black"
        if s < 35:
            if v > 200:
                return "White"
            return "Gray"

        # ── Very dark saturated colours ──────────────────────────────────────
        # Navy, Dark-green, Dark-brown, etc.
        if v < 90:
            if 95 <= h <= 140:
                return "Navy"        # dark blue / navy
            if 35 <= h < 95:
                return "Green"       # dark green
            if 0 <= h <= 20 or h >= 160:
                return "Brown"       # dark warm tones
            return "Black"           # very dark other

        # ── Chromatic colours ─────────────────────────────────────────────────
        # Red wraps around 0 / 180 in OpenCV
        if h <= 8 or h >= 168:
            return "Red"
        if 8 < h <= 20:
            return "Orange" if v >= 120 else "Brown"
        if 20 < h <= 33:
            return "Yellow"
        if 33 < h <= 90:
            return "Green"
        if 90 < h <= 130:
            # Distinguish Navy (dark) from regular Blue (medium/bright)
            return "Navy" if v < 130 else "Blue"
        if 130 < h <= 150:
            return "Purple"
        if 150 < h <= 168:
            return "Pink"

        return "Gray"
