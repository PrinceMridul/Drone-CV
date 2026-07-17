"""
OpenCV HUD visualisation helpers — Phase 5.

Provides two public functions:

  draw_bounding_box(frame, bbox, gesture)
      Draws corner-bracket style bounding box, colour-coded by gesture.

  draw_hud(frame, gesture, confidence, command, battery)
      Renders a semi-transparent info panel (gesture + confidence bar),
      an active-command badge, a battery indicator, and a status bar.
"""

import os
from typing import Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Design tokens — BGR colour palette
# ---------------------------------------------------------------------------
_WHITE      = (255, 255, 255)
_DARK_BG    = ( 15,  15,  15)
_GREY       = (120, 120, 120)
_CONF_BG    = ( 55,  55,  55)
_CONF_FG    = (118, 230,   0)   # lime green confidence bar fill

# Per-gesture accent colours (BGR)
GESTURE_COLOURS: dict = {
    "OPEN_PALM":  ( 50, 220,  50),   # vivid green
    "FIST":       ( 70,  70, 220),   # cobalt blue
    "POINT_UP":   (255, 165,   0),   # amber
    "THUMB_DOWN": ( 50,  50, 220),   # red-blue
    "PEACE_SIGN": (220, 100,  50),   # teal
    "NO_HAND":    (100, 100, 100),   # grey
}

# Battery level thresholds → colours
_BAT_HIGH  = ( 50, 205,  50)   # green   > 50 %
_BAT_MID   = (  0, 165, 255)   # orange  > 20 %
_BAT_LOW   = ( 50,  50, 220)   # red    ≤ 20 %

# Command icon strings shown in the HUD
COMMAND_ICONS: dict = {
    "up":      "^  ASCEND",
    "hover":   "=  HOVER",
    "forward": ">  FORWARD",
    "land":    "v  LAND",
    "back":    "<  BACK",
}

_FONT     = cv2.FONT_HERSHEY_SIMPLEX
_FONT_MON = cv2.FONT_HERSHEY_DUPLEX   # for command badge


# ---------------------------------------------------------------------------
# Helper: semi-transparent filled rectangle
# ---------------------------------------------------------------------------
def _alpha_rect(
    frame: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    colour: Tuple[int, int, int],
    alpha: float = 0.65,
) -> None:
    """Draw a filled rectangle blended onto *frame* in place."""
    overlay = frame.copy()
    cv2.rectangle(overlay, pt1, pt2, colour, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


# ---------------------------------------------------------------------------
# Public drawing functions
# ---------------------------------------------------------------------------

def draw_bounding_box(
    frame: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]],
    gesture: str,
) -> np.ndarray:
    """Draw corner-bracket style bounding box around the detected hand.

    Parameters
    ----------
    frame : np.ndarray
        BGR frame to draw on (modified in place, also returned).
    bbox : tuple or None
        (x, y, width, height) in pixel coordinates.
    gesture : str
        Current gesture label — determines the bracket colour.

    Returns
    -------
    np.ndarray
        The (modified) input frame.
    """
    if bbox is None:
        return frame

    x, y, w, h = bbox
    colour = GESTURE_COLOURS.get(gesture, _WHITE)
    thick  = 2
    corner = min(w, h) // 4   # length of each corner bracket arm

    # Four corner groups: (corner_x, corner_y, h_dir, v_dir)
    corners = [
        (x,     y,     +1, +1),
        (x + w, y,     -1, +1),
        (x,     y + h, +1, -1),
        (x + w, y + h, -1, -1),
    ]
    for cx, cy, hd, vd in corners:
        cv2.line(frame, (cx, cy), (cx + hd * corner, cy), colour, thick + 1)
        cv2.line(frame, (cx, cy), (cx, cy + vd * corner), colour, thick + 1)

    return frame


def draw_hud(
    frame: np.ndarray,
    gesture: str,
    confidence: float,
    command: Optional[str],
    battery: int,
) -> np.ndarray:
    """Render the full HUD overlay onto *frame*.

    Draws:
    * Top-left info panel — gesture label + confidence bar + command
    * Top-right battery gauge
    * Bottom status bar

    Parameters
    ----------
    frame : np.ndarray
        BGR frame (modified in place, also returned).
    gesture : str
        Current predicted gesture label.
    confidence : float
        Prediction confidence in [0, 1].
    command : str or None
        Last dispatched command token (``"up"``, ``"land"``, …) or None.
    battery : int
        Battery percentage 0–100.

    Returns
    -------
    np.ndarray
        The annotated frame.
    """
    h_frame, w_frame = frame.shape[:2]
    g_colour = GESTURE_COLOURS.get(gesture, _WHITE)
    is_mock  = os.getenv("DRONE_MOCK", "0") == "1"

    # ----------------------------------------------------------------
    # TOP-LEFT INFO PANEL
    # ----------------------------------------------------------------
    px, py = 12, 12           # panel origin
    pw, ph = 290, 140         # panel size

    _alpha_rect(frame, (px, py), (px + pw, py + ph), _DARK_BG, alpha=0.70)
    # Coloured border matching the active gesture
    cv2.rectangle(frame, (px, py), (px + pw, py + ph), g_colour, 1)

    # Section label: GESTURE
    cv2.putText(frame, "GESTURE", (px + 8, py + 20),
                _FONT, 0.42, _GREY, 1, cv2.LINE_AA)

    # Gesture name (large, accent colour)
    cv2.putText(frame, gesture, (px + 8, py + 48),
                _FONT, 0.72, g_colour, 2, cv2.LINE_AA)

    # Confidence bar
    bar_x, bar_y = px + 8, py + 58
    bar_w, bar_h = pw - 16, 10
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  _CONF_BG, -1)
    fill = max(0, int(bar_w * min(confidence, 1.0)))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h),
                  _CONF_FG, -1)
    cv2.putText(frame, f"{confidence * 100:.1f}%",
                (bar_x + bar_w + 6, bar_y + 9),
                _FONT, 0.36, _WHITE, 1, cv2.LINE_AA)

    # Section label: COMMAND
    cv2.putText(frame, "COMMAND", (px + 8, py + 86),
                _FONT, 0.40, _GREY, 1, cv2.LINE_AA)

    # Command text
    cmd_text  = COMMAND_ICONS.get(command, "--  IDLE")
    cmd_colour = (
        _BAT_HIGH if command and command not in ("hover", "land") else
        (255, 165, 0) if command == "hover" else
        _BAT_LOW  if command == "land" else
        _GREY
    )
    cv2.putText(frame, cmd_text, (px + 8, py + 115),
                _FONT_MON, 0.58, cmd_colour, 1, cv2.LINE_AA)

    # ----------------------------------------------------------------
    # TOP-RIGHT BATTERY GAUGE
    # ----------------------------------------------------------------
    bat_w, bat_h   = 72, 22
    bat_x = w_frame - bat_w - 16
    bat_y = 14

    bat_colour = (
        _BAT_HIGH if battery > 50 else
        _BAT_MID  if battery > 20 else
        _BAT_LOW
    )

    # Label
    cv2.putText(frame, "BAT", (bat_x - 36, bat_y + 15),
                _FONT, 0.42, _GREY, 1, cv2.LINE_AA)
    # Outer shell
    cv2.rectangle(frame, (bat_x, bat_y),
                  (bat_x + bat_w, bat_y + bat_h), _WHITE, 1)
    # Nub
    cv2.rectangle(frame,
                  (bat_x + bat_w, bat_y + 6),
                  (bat_x + bat_w + 4, bat_y + bat_h - 6),
                  _WHITE, -1)
    # Fill
    fill_w = int((bat_w - 2) * max(0, min(battery, 100)) / 100)
    cv2.rectangle(frame,
                  (bat_x + 1, bat_y + 1),
                  (bat_x + 1 + fill_w, bat_y + bat_h - 1),
                  bat_colour, -1)
    # Percentage text
    cv2.putText(frame, f"{battery}%",
                (bat_x + bat_w // 2 - 14, bat_y + bat_h - 5),
                _FONT, 0.42, _WHITE, 1, cv2.LINE_AA)

    # ----------------------------------------------------------------
    # BOTTOM STATUS BAR
    # ----------------------------------------------------------------
    bar_bottom_y = h_frame - 28
    _alpha_rect(frame, (0, bar_bottom_y), (w_frame, h_frame), _DARK_BG, 0.65)

    mode_tag = "  [MOCK MODE]" if is_mock else ""
    status   = f"q = land & exit  |  Drone CV v1.0{mode_tag}"
    cv2.putText(frame, status,
                (10, h_frame - 9),
                _FONT, 0.38, _GREY, 1, cv2.LINE_AA)

    # FPS hint on the right
    cv2.putText(frame, "~30 FPS",
                (w_frame - 75, h_frame - 9),
                _FONT, 0.36, _GREY, 1, cv2.LINE_AA)

    return frame
