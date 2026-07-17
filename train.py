"""
train.py — Phase 3: Gesture model training.

Procedurally generates synthetic (21, 3) landmark arrays for five gestures,
trains a dense-layer neural network, and saves:

  models/gesture_model.keras  — compiled Keras model
  models/labels.json          — {"0": "OPEN_PALM", "1": "FIST", …}

Run
---
    python train.py

The script is self-contained and does not require a real webcam or drone.
Replace the synthetic data section with real recordings if you have them.
"""

import os
import json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from utils.preprocessing import preprocess_landmarks

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GESTURES       = ["OPEN_PALM", "FIST", "POINT_UP", "THUMB_DOWN", "PEACE_SIGN"]
N_SAMPLES      = 2500    # synthetic samples per class
NOISE_STD_XY   = 0.018   # per-landmark positional jitter (x, y)
NOISE_STD_Z    = 0.006   # per-landmark depth jitter
GLOBAL_OFFSET  = 0.10    # max random global hand translation (x, y)
GLOBAL_SCALE   = (0.80, 1.20)   # random hand size range

EPOCHS         = 80
BATCH_SIZE     = 64
LR             = 1e-3
MODELS_DIR     = "models"
MODEL_PATH     = os.path.join(MODELS_DIR, "gesture_model.keras")
LABELS_PATH    = os.path.join(MODELS_DIR, "labels.json")
SEED           = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------------------------------------------------------------------
# Base landmark positions (21 × 3) for each gesture
# ---------------------------------------------------------------------------
# Coordinate system:
#   x in [0, 1]  — normalised horizontal (left → right)
#   y in [0, 1]  — normalised vertical   (top  → bottom)
#   z ≈ 0        — depth (small positive = closer)
#
# Wrist is always at index 0.  Fingers are numbered:
#   Thumb  : 1-4  (CMC, MCP, IP, TIP)
#   Index  : 5-8  (MCP, PIP, DIP, TIP)
#   Middle : 9-12
#   Ring   : 13-16
#   Pinky  : 17-20

# OPEN_PALM — all fingers fully extended and spread
_OPEN_PALM = np.array([
    [0.50, 0.85, 0.00],  # 0  Wrist
    [0.35, 0.76, 0.02],  # 1  Thumb CMC
    [0.26, 0.66, 0.02],  # 2  Thumb MCP
    [0.19, 0.56, 0.02],  # 3  Thumb IP
    [0.13, 0.47, 0.02],  # 4  Thumb TIP
    [0.41, 0.67, 0.00],  # 5  Index MCP
    [0.39, 0.54, 0.00],  # 6  Index PIP
    [0.38, 0.42, 0.00],  # 7  Index DIP
    [0.37, 0.31, 0.00],  # 8  Index TIP
    [0.50, 0.65, 0.00],  # 9  Middle MCP
    [0.50, 0.51, 0.00],  # 10 Middle PIP
    [0.50, 0.39, 0.00],  # 11 Middle DIP
    [0.50, 0.27, 0.00],  # 12 Middle TIP
    [0.59, 0.67, 0.00],  # 13 Ring MCP
    [0.61, 0.54, 0.00],  # 14 Ring PIP
    [0.62, 0.42, 0.00],  # 15 Ring DIP
    [0.63, 0.31, 0.00],  # 16 Ring TIP
    [0.67, 0.71, 0.00],  # 17 Pinky MCP
    [0.70, 0.60, 0.00],  # 18 Pinky PIP
    [0.72, 0.50, 0.00],  # 19 Pinky DIP
    [0.73, 0.41, 0.00],  # 20 Pinky TIP
], dtype=np.float32)

# FIST — all fingers tightly curled, tips near the palm
_FIST = np.array([
    [0.50, 0.85, 0.00],  # 0  Wrist
    [0.38, 0.77, 0.05],  # 1  Thumb CMC
    [0.33, 0.69, 0.05],  # 2  Thumb MCP
    [0.37, 0.66, 0.05],  # 3  Thumb IP
    [0.43, 0.65, 0.05],  # 4  Thumb TIP
    [0.43, 0.68, 0.00],  # 5  Index MCP
    [0.44, 0.74, 0.00],  # 6  Index PIP
    [0.45, 0.77, 0.00],  # 7  Index DIP
    [0.45, 0.78, 0.00],  # 8  Index TIP
    [0.50, 0.67, 0.00],  # 9  Middle MCP
    [0.51, 0.73, 0.00],  # 10 Middle PIP
    [0.52, 0.76, 0.00],  # 11 Middle DIP
    [0.52, 0.77, 0.00],  # 12 Middle TIP
    [0.57, 0.68, 0.00],  # 13 Ring MCP
    [0.58, 0.73, 0.00],  # 14 Ring PIP
    [0.58, 0.76, 0.00],  # 15 Ring DIP
    [0.58, 0.77, 0.00],  # 16 Ring TIP
    [0.63, 0.72, 0.00],  # 17 Pinky MCP
    [0.63, 0.76, 0.00],  # 18 Pinky PIP
    [0.63, 0.78, 0.00],  # 19 Pinky DIP
    [0.63, 0.79, 0.00],  # 20 Pinky TIP
], dtype=np.float32)

# POINT_UP — index extended upward, all other fingers curled
_POINT_UP = np.array([
    [0.50, 0.85, 0.00],  # 0  Wrist
    [0.38, 0.77, 0.05],  # 1  Thumb CMC
    [0.33, 0.69, 0.05],  # 2  Thumb MCP
    [0.37, 0.66, 0.05],  # 3  Thumb IP
    [0.43, 0.65, 0.05],  # 4  Thumb TIP
    [0.45, 0.68, 0.00],  # 5  Index MCP   ← index starts curled position
    [0.45, 0.55, 0.00],  # 6  Index PIP   ← but extends straight up
    [0.45, 0.43, 0.00],  # 7  Index DIP
    [0.45, 0.30, 0.00],  # 8  Index TIP
    [0.52, 0.67, 0.00],  # 9  Middle MCP
    [0.53, 0.73, 0.00],  # 10 Middle PIP  (curled)
    [0.54, 0.76, 0.00],  # 11 Middle DIP
    [0.54, 0.77, 0.00],  # 12 Middle TIP
    [0.58, 0.68, 0.00],  # 13 Ring MCP
    [0.59, 0.73, 0.00],  # 14 Ring PIP   (curled)
    [0.59, 0.76, 0.00],  # 15 Ring DIP
    [0.59, 0.77, 0.00],  # 16 Ring TIP
    [0.64, 0.72, 0.00],  # 17 Pinky MCP
    [0.64, 0.76, 0.00],  # 18 Pinky PIP  (curled)
    [0.63, 0.78, 0.00],  # 19 Pinky DIP
    [0.63, 0.79, 0.00],  # 20 Pinky TIP
], dtype=np.float32)

# THUMB_DOWN — fist with thumb extended downward
# Hand is held at a different vertical position (wrist higher in frame)
_THUMB_DOWN = np.array([
    [0.50, 0.45, 0.00],  # 0  Wrist (higher up — hand inverted)
    [0.44, 0.52, 0.02],  # 1  Thumb CMC
    [0.40, 0.62, 0.02],  # 2  Thumb MCP
    [0.37, 0.73, 0.02],  # 3  Thumb IP
    [0.35, 0.83, 0.02],  # 4  Thumb TIP  ← pointing downward
    [0.57, 0.50, 0.00],  # 5  Index MCP
    [0.58, 0.55, 0.00],  # 6  Index PIP  (curled over)
    [0.58, 0.59, 0.00],  # 7  Index DIP
    [0.58, 0.61, 0.00],  # 8  Index TIP
    [0.57, 0.48, 0.00],  # 9  Middle MCP
    [0.59, 0.53, 0.00],  # 10 Middle PIP (curled)
    [0.59, 0.57, 0.00],  # 11 Middle DIP
    [0.59, 0.59, 0.00],  # 12 Middle TIP
    [0.58, 0.50, 0.00],  # 13 Ring MCP
    [0.60, 0.55, 0.00],  # 14 Ring PIP   (curled)
    [0.60, 0.59, 0.00],  # 15 Ring DIP
    [0.60, 0.61, 0.00],  # 16 Ring TIP
    [0.60, 0.53, 0.00],  # 17 Pinky MCP
    [0.62, 0.57, 0.00],  # 18 Pinky PIP  (curled)
    [0.62, 0.60, 0.00],  # 19 Pinky DIP
    [0.62, 0.62, 0.00],  # 20 Pinky TIP
], dtype=np.float32)

# PEACE_SIGN — index and middle extended, others curled (V sign)
_PEACE_SIGN = np.array([
    [0.50, 0.85, 0.00],  # 0  Wrist
    [0.38, 0.77, 0.05],  # 1  Thumb CMC
    [0.33, 0.69, 0.05],  # 2  Thumb MCP
    [0.37, 0.66, 0.05],  # 3  Thumb IP
    [0.43, 0.65, 0.05],  # 4  Thumb TIP  (tucked)
    [0.43, 0.68, 0.00],  # 5  Index MCP
    [0.41, 0.55, 0.00],  # 6  Index PIP  ← extended, angled slightly left
    [0.40, 0.42, 0.00],  # 7  Index DIP
    [0.39, 0.30, 0.00],  # 8  Index TIP
    [0.52, 0.67, 0.00],  # 9  Middle MCP
    [0.52, 0.53, 0.00],  # 10 Middle PIP ← extended, slightly right of index
    [0.52, 0.41, 0.00],  # 11 Middle DIP
    [0.52, 0.28, 0.00],  # 12 Middle TIP
    [0.59, 0.68, 0.00],  # 13 Ring MCP
    [0.60, 0.73, 0.00],  # 14 Ring PIP   (curled)
    [0.60, 0.77, 0.00],  # 15 Ring DIP
    [0.60, 0.78, 0.00],  # 16 Ring TIP
    [0.65, 0.72, 0.00],  # 17 Pinky MCP
    [0.65, 0.76, 0.00],  # 18 Pinky PIP  (curled)
    [0.64, 0.79, 0.00],  # 19 Pinky DIP
    [0.64, 0.80, 0.00],  # 20 Pinky TIP
], dtype=np.float32)

GESTURE_BASES: dict = {
    "OPEN_PALM":  _OPEN_PALM,
    "FIST":       _FIST,
    "POINT_UP":   _POINT_UP,
    "THUMB_DOWN": _THUMB_DOWN,
    "PEACE_SIGN": _PEACE_SIGN,
}


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def _augment_sample(base: np.ndarray) -> np.ndarray:
    """Apply random augmentations to a base (21, 3) landmark array.

    Augmentations applied
    ---------------------
    * Random global translation (hand can appear anywhere in the frame)
    * Random global scale       (different hand sizes / camera distances)
    * Per-landmark Gaussian noise (simulates MediaPipe imprecision)

    Returns a clipped (21, 3) float32 array.
    """
    sample = base.copy()

    # Global scale — resize the hand around its wrist anchor
    scale = np.random.uniform(*GLOBAL_SCALE)
    wrist = sample[0].copy()
    sample = wrist + (sample - wrist) * scale

    # Global translation — shift entire hand in x and y
    dx = np.random.uniform(-GLOBAL_OFFSET, GLOBAL_OFFSET)
    dy = np.random.uniform(-GLOBAL_OFFSET, GLOBAL_OFFSET)
    sample[:, 0] += dx
    sample[:, 1] += dy

    # Per-landmark noise
    xy_noise = np.random.randn(21, 2) * NOISE_STD_XY
    z_noise  = np.random.randn(21, 1) * NOISE_STD_Z
    sample[:, :2] += xy_noise
    sample[:, 2:]  += z_noise

    return np.clip(sample, 0.0, 1.0).astype(np.float32)


def generate_dataset() -> tuple:
    """Generate (X, y) synthetic landmark dataset for all 5 gestures.

    Returns
    -------
    X : np.ndarray, shape (N_GESTURES × N_SAMPLES, 63)
        Pre-processed (wrist-centred) feature vectors.
    y : np.ndarray, shape (N_GESTURES × N_SAMPLES,)
        Integer class labels.
    """
    X_parts, y_parts = [], []

    for class_idx, gesture in enumerate(GESTURES):
        base = GESTURE_BASES[gesture]
        print(f"  Generating {N_SAMPLES:,} samples for [{gesture}] …")

        samples = []
        for _ in range(N_SAMPLES):
            raw      = _augment_sample(base)          # (21, 3) with augmentation
            features = preprocess_landmarks(raw)      # (63,)  wrist-centred
            samples.append(features)

        X_parts.append(np.array(samples, dtype=np.float32))
        y_parts.append(np.full(N_SAMPLES, class_idx, dtype=np.int32))

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)

    # Shuffle
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

def build_model(input_dim: int = 63, n_classes: int = 5) -> tf.keras.Model:
    """Build a compact dense neural network for landmark classification.

    Architecture
    ------------
    Input (63) → Dense(256) → BN → Dropout → Dense(128) → BN → Dropout
               → Dense(64) → Dropout → Dense(n_classes, softmax)
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,), name="landmarks"),

        tf.keras.layers.Dense(256, name="dense_1"),
        tf.keras.layers.BatchNormalization(name="bn_1"),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.Dropout(0.30, name="drop_1"),

        tf.keras.layers.Dense(128, name="dense_2"),
        tf.keras.layers.BatchNormalization(name="bn_2"),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.Dropout(0.30, name="drop_2"),

        tf.keras.layers.Dense(64, name="dense_3"),
        tf.keras.layers.BatchNormalization(name="bn_3"),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.Dropout(0.20, name="drop_3"),

        tf.keras.layers.Dense(n_classes, activation="softmax", name="predictions"),
    ], name="gesture_classifier")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  Drone CV — Gesture Model Training")
    print("=" * 60)

    # Ensure models/ directory exists
    os.makedirs(MODELS_DIR, exist_ok=True)

    # --- Generate synthetic data ---
    print("\n[1/4] Generating synthetic landmark data …")
    X, y = generate_dataset()
    print(f"      Dataset shape: X={X.shape}  y={y.shape}")

    # --- Train / validation split ---
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    print(f"      Train={len(X_train):,}  Val={len(X_val):,}")

    # --- Build model ---
    print("\n[2/4] Building model …")
    model = build_model(input_dim=X.shape[1], n_classes=len(GESTURES))
    model.summary()

    # --- Callbacks ---
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=12,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # --- Train ---
    print(f"\n[3/4] Training for up to {EPOCHS} epochs …")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )

    # --- Evaluate ---
    print("\n[4/4] Final evaluation on validation set:")
    loss, acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"      Val loss={loss:.4f}   Val accuracy={acc * 100:.2f}%")

    if acc < 0.90:
        print("  [WARNING] Accuracy below 90% — consider increasing N_SAMPLES "
              "or adding more augmentation variance.")

    # --- Save ---
    model.save(MODEL_PATH)
    print(f"\n  Model saved  ->  {MODEL_PATH}")

    label_map = {str(i): g for i, g in enumerate(GESTURES)}
    with open(LABELS_PATH, "w", encoding="utf-8") as fh:
        json.dump(label_map, fh, indent=2)
    print(f"  Labels saved ->  {LABELS_PATH}")

    print("\n  Done!  Run `python main.py` (with DRONE_MOCK=1 for software demo).")
    print("=" * 60)


if __name__ == "__main__":
    main()
