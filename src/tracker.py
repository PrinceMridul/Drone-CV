"""
Hand tracking module — Phase 2.

Wraps MediaPipe Hands to:
  * detect a single hand in a BGR webcam frame
  * return the 21 keypoint (x, y, z) array as a NumPy (21, 3) float32 array
  * return the hand bounding box in pixel coordinates
  * draw the landmark skeleton on a copy of the frame

Usage
-----
    tracker = HandTracker()
    annotated, landmarks, bbox = tracker.process(bgr_frame)
    tracker.release()
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, Tuple


class HandTracker:
    """Real-time hand landmark detector backed by MediaPipe Hands.

    Parameters
    ----------
    max_hands : int
        Maximum number of hands to detect (only the first is used for
        gesture classification).
    detection_confidence : float
        Minimum confidence for initial hand detection [0, 1].
    tracking_confidence : float
        Minimum confidence to continue tracking a detected hand [0, 1].
    bbox_padding : int
        Extra pixels to add around the detected hand for the bounding box.
    """

    def __init__(
        self,
        max_hands: int = 1,
        detection_confidence: float = 0.70,
        tracking_confidence: float = 0.60,
        bbox_padding: int = 20,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._bbox_padding = bbox_padding

        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        bgr_frame: np.ndarray,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        """Detect the dominant hand and extract its landmarks.

        Parameters
        ----------
        bgr_frame : np.ndarray
            A single BGR frame from OpenCV VideoCapture.

        Returns
        -------
        annotated_frame : np.ndarray
            A copy of the input frame with MediaPipe skeleton drawn on it.
        landmarks : np.ndarray or None
            Shape (21, 3), dtype float32.  Normalised (x, y, z) coordinates
            in [0, 1].  *None* when no hand is detected.
        bbox : tuple or None
            (x, y, width, height) bounding box in **pixel** coordinates,
            with `bbox_padding` applied.  *None* when no hand is detected.
        """
        # MediaPipe requires RGB and a writable array for the internal copy
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        annotated = bgr_frame.copy()
        landmarks: Optional[np.ndarray] = None
        bbox: Optional[Tuple[int, int, int, int]] = None

        if results.multi_hand_landmarks:
            # Use only the first detected hand
            hand_lms = results.multi_hand_landmarks[0]

            # Draw the MediaPipe skeleton on the annotated frame
            self._mp_draw.draw_landmarks(
                annotated,
                hand_lms,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_styles.get_default_hand_landmarks_style(),
                self._mp_styles.get_default_hand_connections_style(),
            )

            h, w, _ = bgr_frame.shape
            lm_list: list = []
            px_x: list = []
            px_y: list = []

            for lm in hand_lms.landmark:
                lm_list.append([lm.x, lm.y, lm.z])
                px_x.append(int(lm.x * w))
                px_y.append(int(lm.y * h))

            landmarks = np.array(lm_list, dtype=np.float32)  # (21, 3)

            # Compute bounding box with padding, clamped to frame edges
            pad = self._bbox_padding
            x_min = max(0, min(px_x) - pad)
            y_min = max(0, min(px_y) - pad)
            x_max = min(w, max(px_x) + pad)
            y_max = min(h, max(px_y) + pad)
            bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

        return annotated, landmarks, bbox

    def release(self) -> None:
        """Release MediaPipe resources. Call when the pipeline shuts down."""
        self._hands.close()
