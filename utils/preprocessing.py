"""
Landmark pre-processing utilities shared between train.py and classifier.py.

The single exported function, preprocess_landmarks(), converts a raw
MediaPipe (21, 3) landmark array into a translation-invariant (63,) feature
vector by centering on the wrist keypoint.  This makes the classifier
robust to where the hand appears inside the video frame.
"""

import numpy as np


def preprocess_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Normalise a (21, 3) MediaPipe landmark array.

    Steps
    -----
    1. Translate so that the wrist (landmark 0) is at the origin.
    2. Flatten to a (63,) float32 vector.

    The caller is responsible for ensuring *landmarks* has shape (21, 3)
    before passing it in.

    Parameters
    ----------
    landmarks : np.ndarray, shape (21, 3)
        Raw normalised (x, y, z) coordinates as returned by MediaPipe.

    Returns
    -------
    np.ndarray, shape (63,), dtype float32
        Translation-invariant feature vector ready for model inference or
        training.
    """
    if landmarks.shape != (21, 3):
        raise ValueError(
            f"Expected landmark array of shape (21, 3), got {landmarks.shape}"
        )

    # Translate so wrist = origin (removes global hand position bias)
    wrist = landmarks[0].copy()
    relative = landmarks - wrist  # shape (21, 3)

    return relative.flatten().astype(np.float32)
