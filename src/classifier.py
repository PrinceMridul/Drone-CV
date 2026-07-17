"""
Gesture classifier — Phase 3 inference module.

Loads the trained Keras model produced by train.py and exposes a single
`predict()` method that accepts a raw (21, 3) MediaPipe landmark array
and returns (gesture_label, confidence).

Usage
-----
    clf = GestureClassifier()
    label, conf = clf.predict(landmarks)   # landmarks shape (21, 3)
"""

import os
import json
from typing import Tuple

import numpy as np
import tensorflow as tf

from utils.preprocessing import preprocess_landmarks

# ---------------------------------------------------------------------------
# Canonical paths (relative to project root where main.py is executed from)
# ---------------------------------------------------------------------------
_DEFAULT_MODEL_PATH = os.path.join("models", "gesture_model.keras")
_DEFAULT_LABELS_PATH = os.path.join("models", "labels.json")


class GestureClassifier:
    """Lightweight gesture classifier backed by a Keras dense-layer network.

    Parameters
    ----------
    model_path : str
        Path to the saved .keras model file.
    labels_path : str
        Path to the labels.json file mapping ``{"0": "OPEN_PALM", ...}``.
    confidence_threshold : float
        Predictions below this threshold are reported as ``"NO_HAND"`` with
        the raw confidence value.  Default is 0.60.

    Raises
    ------
    FileNotFoundError
        If the model or label map files do not exist (i.e. train.py has not
        been run yet).
    """

    def __init__(
        self,
        model_path: str = _DEFAULT_MODEL_PATH,
        labels_path: str = _DEFAULT_LABELS_PATH,
        confidence_threshold: float = 0.60,
    ) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at '{model_path}'.\n"
                "Run `python train.py` first to generate the model."
            )
        if not os.path.exists(labels_path):
            raise FileNotFoundError(
                f"Label map not found at '{labels_path}'.\n"
                "Run `python train.py` first to generate the label map."
            )

        self._model: tf.keras.Model = tf.keras.models.load_model(model_path)
        self._threshold = confidence_threshold

        with open(labels_path, "r", encoding="utf-8") as fh:
            # keys are stringified ints: {"0": "OPEN_PALM", "1": "FIST", …}
            self._labels: dict = json.load(fh)

        print(
            f"[GestureClassifier] Model loaded from '{model_path}'. "
            f"Classes: {list(self._labels.values())}"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, landmarks: np.ndarray) -> Tuple[str, float]:
        """Classify a hand gesture from MediaPipe landmarks.

        Parameters
        ----------
        landmarks : np.ndarray or None
            Raw (21, 3) float32 landmark array from HandTracker.process().
            Pass ``None`` (or an array that is None) when no hand is visible.

        Returns
        -------
        label : str
            Predicted gesture name, e.g. ``"OPEN_PALM"`` or ``"NO_HAND"``.
        confidence : float
            Softmax probability of the predicted class in [0, 1].
        """
        if landmarks is None:
            return "NO_HAND", 0.0

        # Pre-process: center on wrist → flatten to (63,)
        features = preprocess_landmarks(landmarks)          # (63,)
        x = features.reshape(1, -1)                        # (1, 63)

        # Forward pass (suppress verbose output)
        probs: np.ndarray = self._model.predict(x, verbose=0)[0]  # (n_classes,)

        idx = int(np.argmax(probs))
        confidence = float(probs[idx])
        label = self._labels.get(str(idx), "UNKNOWN")

        # Fall back to NO_HAND if the model is not confident
        if confidence < self._threshold:
            return "NO_HAND", confidence

        return label, confidence
