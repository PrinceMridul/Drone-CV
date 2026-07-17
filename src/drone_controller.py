"""
Drone controller — Phase 4.

Wraps djitellopy.Tello (or a software MockTello) and maps gesture labels
to Tello SDK commands with a two-stage debounce:

  1. STREAK  — the same gesture must appear for STREAK_REQUIRED consecutive
               frames before a command is dispatched.
  2. COOLDOWN — at least COOLDOWN_SECONDS must have elapsed since the last
               dispatched command.

Set the environment variable DRONE_MOCK=1 to run without physical hardware:

    Windows PowerShell:  $env:DRONE_MOCK = "1"; python main.py
    Linux / macOS:       DRONE_MOCK=1 python main.py

Usage
-----
    ctrl = DroneController()
    dispatched = ctrl.execute("OPEN_PALM")   # returns command str or None
    battery    = ctrl.get_battery()
    ctrl.safe_shutdown()
"""

import os
import time
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------------
MOCK_MODE: bool = os.getenv("DRONE_MOCK", "0") == "1"

STREAK_REQUIRED: int   = 10    # consecutive frames with identical gesture
COOLDOWN_SECONDS: float = 1.5  # minimum seconds between dispatched commands
MOVE_CM: int            = 30   # cm per move_forward / move_back / move_up call

# Gesture label → low-level command token
GESTURE_COMMANDS: dict = {
    "OPEN_PALM":  "up",
    "FIST":       "hover",
    "POINT_UP":   "forward",
    "THUMB_DOWN": "land",
    "PEACE_SIGN": "back",
    "NO_HAND":    None,   # no action when hand is absent
}

# ---------------------------------------------------------------------------
# SDK import — deferred so MOCK_MODE avoids hard dependency on djitellopy
# ---------------------------------------------------------------------------
if not MOCK_MODE:
    try:
        from djitellopy import Tello as _TelloSDK
    except ImportError as exc:
        raise ImportError(
            "djitellopy is not installed.  Install it with:\n"
            "    pip install djitellopy\n"
            "Or test without a drone using DRONE_MOCK=1."
        ) from exc


# ---------------------------------------------------------------------------
# Software mock — mirrors the djitellopy.Tello interface used by this module
# ---------------------------------------------------------------------------
class _MockTello:
    """Prints commands to stdout instead of sending them over Wi-Fi."""

    def __init__(self) -> None:
        self._battery: int = 85
        self._flying: bool = False
        print("[MockTello] Initialised.  All drone commands print to console.")

    def connect(self) -> None:
        print("[MockTello] connect()")

    def takeoff(self) -> None:
        self._flying = True
        print("[MockTello] takeoff()")

    def land(self) -> None:
        self._flying = False
        print("[MockTello] land()")

    def move_up(self, cm: int) -> None:
        print(f"[MockTello] move_up({cm} cm)")

    def move_forward(self, cm: int) -> None:
        print(f"[MockTello] move_forward({cm} cm)")

    def move_back(self, cm: int) -> None:
        print(f"[MockTello] move_back({cm} cm)")

    def send_rc_control(
        self,
        left_right: int,
        forward_back: int,
        up_down: int,
        yaw: int,
    ) -> None:
        print(
            f"[MockTello] RC control — lr={left_right:+d} fb={forward_back:+d} "
            f"ud={up_down:+d} yaw={yaw:+d}"
        )

    def get_battery(self) -> int:
        return self._battery

    def streamoff(self) -> None:
        print("[MockTello] streamoff()")

    def end(self) -> None:
        print("[MockTello] end()")


# ---------------------------------------------------------------------------
# Main controller class
# ---------------------------------------------------------------------------
class DroneController:
    """High-level interface over djitellopy (or MockTello in mock mode).

    Manages debouncing so that the classifier's ~30 FPS output does not
    flood the drone with conflicting commands.

    Parameters
    ----------
    takeoff_on_init : bool
        Whether to call takeoff() immediately after connecting.
        Default is True.
    """

    def __init__(self, takeoff_on_init: bool = True) -> None:
        self._streak: dict          = {}      # gesture → consecutive frame count
        self._last_gesture: Optional[str] = None
        self._last_command_time: float    = 0.0
        self._current_command: Optional[str] = None
        self._battery: int          = 0
        self._battery_ts: float     = 0.0
        self._battery_interval: float = 5.0  # seconds between battery polls

        if MOCK_MODE:
            logger.info("DRONE_MOCK=1 — using software mock.")
            print("[DroneController] MOCK MODE active.")
            self.tello = _MockTello()
        else:
            self.tello = _TelloSDK()

        try:
            self.tello.connect()
            self._battery = self.tello.get_battery()
            logger.info("Drone connected.  Battery: %d%%", self._battery)
            print(f"[DroneController] Connected.  Battery: {self._battery}%%")
            if takeoff_on_init:
                self.tello.takeoff()
                print("[DroneController] Drone airborne.")
        except Exception as exc:
            logger.error("Drone init failed: %s", exc)
            raise

    # ------------------------------------------------------------------
    # Command dispatch
    # ------------------------------------------------------------------

    def execute(self, gesture: str) -> Optional[str]:
        """Attempt to dispatch a drone command for the given gesture.

        A command is only sent when both debounce conditions are met:
          * The streak counter for *gesture* has reached STREAK_REQUIRED.
          * At least COOLDOWN_SECONDS have elapsed since the last dispatch.

        Parameters
        ----------
        gesture : str
            Gesture label from GestureClassifier.predict().

        Returns
        -------
        str or None
            The dispatched command token (e.g. ``"up"``, ``"land"``),
            or ``None`` if the debounce gate is still closed.
        """
        command = GESTURE_COMMANDS.get(gesture)

        # Unknown gesture or no-hand — reset streak tracking
        if command is None and gesture != "NO_HAND":
            logger.warning("Unknown gesture '%s' — ignoring.", gesture)
            self._streak.clear()
            return None

        if gesture == "NO_HAND":
            # Don't reset the streak for transient occlusions; just skip
            return None

        # ---- Streak tracking ----------------------------------------
        if gesture == self._last_gesture:
            self._streak[gesture] = self._streak.get(gesture, 0) + 1
        else:
            # Gesture changed — reset all streaks
            self._streak = {gesture: 1}
            self._last_gesture = gesture

        streak = self._streak.get(gesture, 0)
        now = time.monotonic()
        cooldown_ok = (now - self._last_command_time) >= COOLDOWN_SECONDS
        streak_ok   = streak >= STREAK_REQUIRED

        if not (streak_ok and cooldown_ok):
            return None

        # ---- Dispatch -----------------------------------------------
        self._last_command_time = now
        self._streak[gesture]   = 0          # reset after dispatch

        try:
            if command == "up":
                self.tello.move_up(MOVE_CM)
            elif command == "hover":
                self.tello.send_rc_control(0, 0, 0, 0)
            elif command == "forward":
                self.tello.move_forward(MOVE_CM)
            elif command == "land":
                self.tello.land()
            elif command == "back":
                self.tello.move_back(MOVE_CM)

            self._current_command = command
            logger.info("Dispatched: %s  (gesture=%s, streak=%d)", command, gesture, streak)
            print(f"[DroneController] ▶  {command.upper()}  (gesture={gesture})")
            return command

        except Exception as exc:
            logger.error("Command '%s' failed: %s", command, exc)
            return None

    # ------------------------------------------------------------------
    # Telemetry
    # ------------------------------------------------------------------

    def get_battery(self) -> int:
        """Return the cached battery percentage, refreshed every 5 seconds."""
        now = time.monotonic()
        if (now - self._battery_ts) >= self._battery_interval:
            try:
                self._battery = self.tello.get_battery()
                self._battery_ts = now
            except Exception:
                pass  # keep the last known value on error
        return self._battery

    @property
    def current_command(self) -> Optional[str]:
        """The last successfully dispatched command token."""
        return self._current_command

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def safe_shutdown(self) -> None:
        """Land the drone (if airborne) and release the connection."""
        print("[DroneController] Initiating safe shutdown …")
        try:
            self.tello.land()
        except Exception as exc:
            logger.error("land() failed during shutdown: %s", exc)
        try:
            self.tello.end()
        except Exception as exc:
            logger.error("end() failed during shutdown: %s", exc)
        print("[DroneController] Shutdown complete.")
