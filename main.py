"""
main.py — Phase 5: Pipeline orchestration.

Ties together HandTracker → GestureClassifier → DroneController and renders
a live OpenCV window with full HUD overlay.

Run (mock mode — no drone required):
    Windows PowerShell:  $env:DRONE_MOCK = "1"; python main.py
    Linux / macOS:       DRONE_MOCK=1 python main.py

Run (real Tello — connect to TELLO-XXXXXX Wi-Fi first):
    python main.py

Controls:
    q  — graceful land + disconnect + exit
    Ctrl+C — same effect via KeyboardInterrupt handler
"""

import os
import sys
import logging
import time

import cv2

from src.tracker import HandTracker
from src.classifier import GestureClassifier
from src.drone_controller import DroneController
from utils.visualizer import draw_bounding_box, draw_hud

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0          # Change if your webcam is on a different index
TARGET_FPS   = 30
FRAME_W      = 1280
FRAME_H      = 720
WINDOW_TITLE = "Drone CV — Hand Gesture Control"


# ---------------------------------------------------------------------------
# Graceful shutdown helper
# ---------------------------------------------------------------------------
_drone: DroneController | None = None


def _shutdown(cap: cv2.VideoCapture, tracker: HandTracker) -> None:
    """Release all resources and land the drone safely."""
    logger.info("Initiating graceful shutdown …")
    cap.release()
    cv2.destroyAllWindows()
    tracker.release()
    if _drone is not None:
        _drone.safe_shutdown()
    logger.info("All resources released.  Goodbye.")


# ---------------------------------------------------------------------------
# FPS counter
# ---------------------------------------------------------------------------
class _FPSCounter:
    def __init__(self, smoothing: int = 30) -> None:
        self._times: list = []
        self._smoothing = smoothing

    def tick(self) -> float:
        now = time.monotonic()
        self._times.append(now)
        if len(self._times) > self._smoothing:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    global _drone

    logger.info("Starting Drone CV pipeline …")
    is_mock = os.getenv("DRONE_MOCK", "0") == "1"
    if is_mock:
        logger.info("DRONE_MOCK=1 — hardware commands will be printed to console.")

    # ---- 1. Load gesture classifier (requires train.py to have been run) ----
    try:
        classifier = GestureClassifier()
    except FileNotFoundError as exc:
        logger.error(str(exc))
        sys.exit(1)

    # ---- 2. Connect to drone (or mock) ----
    try:
        _drone = DroneController(takeoff_on_init=True)
    except Exception as exc:
        logger.error("Drone initialisation failed: %s", exc)
        sys.exit(1)

    # ---- 3. Initialise hand tracker ----
    tracker = HandTracker()

    # ---- 4. Open webcam ----
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        logger.error(
            "Cannot open webcam (index=%d). "
            "Try changing CAMERA_INDEX in main.py.",
            CAMERA_INDEX,
        )
        _drone.safe_shutdown()
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    logger.info("Pipeline running.  Press 'q' to land and exit.")

    fps_counter            = _FPSCounter()
    current_command: str | None = None

    # ----------------------------------------------------------------
    # Main loop
    # ----------------------------------------------------------------
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Webcam frame read failed — retrying …")
                time.sleep(0.01)
                continue

            # Mirror so the user's left hand appears on the left side of screen
            frame = cv2.flip(frame, 1)

            # -- Hand tracking --
            annotated_frame, landmarks, bbox = tracker.process(frame)

            # -- Gesture classification --
            gesture, confidence = classifier.predict(landmarks)

            # -- Drone command (debounced) --
            dispatched = _drone.execute(gesture)
            if dispatched is not None:
                current_command = dispatched

            # -- Telemetry --
            battery = _drone.get_battery()

            # -- FPS --
            fps = fps_counter.tick()

            # -- HUD overlay --
            annotated_frame = draw_bounding_box(annotated_frame, bbox, gesture)
            annotated_frame = draw_hud(
                annotated_frame, gesture, confidence, current_command, battery
            )

            # Draw FPS in the top-right corner (below battery)
            h_f, w_f = annotated_frame.shape[:2]
            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (w_f - 90, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (100, 100, 100),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_TITLE, annotated_frame)

            # Check for quit key
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("'q' pressed — shutting down.")
                break

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received — shutting down.")

    except Exception as exc:
        logger.error("Unexpected error in main loop: %s", exc, exc_info=True)

    finally:
        _shutdown(cap, tracker)


if __name__ == "__main__":
    main()
