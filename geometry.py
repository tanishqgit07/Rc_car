"""Pixel -> floor-plane conversion. Car frame: x = forward (cm), y = right (cm), origin = rear axle."""

import math
from typing import Optional

import config


def pixel_to_car_frame(
    u: float,
    v: float,
    pan_angle_deg: float,
    frame_w: int = config.FRAME_WIDTH,
    frame_h: int = config.FRAME_HEIGHT,
) -> Optional[tuple[float, float]]:
    """Project pixel (u, v) seen with the camera panned to pan_angle_deg onto the floor.

    Returns (x_cm, y_cm) in the car frame, or None if the ray never hits the floor in range
    (above horizon, too close or too far).
    """
    fx = (frame_w / 2.0) / math.tan(math.radians(config.CAMERA_HFOV_DEG) / 2.0)
    xc = (u - frame_w / 2.0) / fx
    yc = (v - frame_h / 2.0) / fx
    tilt = math.radians(config.CAMERA_TILT_DEG)

    forward = math.cos(tilt) - yc * math.sin(tilt)
    down = math.sin(tilt) + yc * math.cos(tilt)
    if down <= 1e-3 or forward <= 1e-3:
        return None

    t = config.CAMERA_HEIGHT_CM / down
    fwd_cm, right_cm = t * forward, t * xc

    beta = math.radians((pan_angle_deg - 90.0) * config.SCAN_PAN_SIGN)
    x = fwd_cm * math.cos(beta) - right_cm * math.sin(beta) + config.CAMERA_FORWARD_OFFSET_CM
    y = fwd_cm * math.sin(beta) + right_cm * math.cos(beta)

    if not (config.SLOT_MIN_RANGE_CM <= math.hypot(x, y) <= config.SLOT_MAX_RANGE_CM):
        return None
    return round(x, 1), round(y, 1)


def car_frame_to_pixel(x: float, y: float, pan_angle_deg: float,
                       frame_w: int = config.FRAME_WIDTH, frame_h: int = config.FRAME_HEIGHT):
    """Inverse of pixel_to_car_frame (used by tests and for drawing)."""
    x -= config.CAMERA_FORWARD_OFFSET_CM
    beta = math.radians((pan_angle_deg - 90.0) * config.SCAN_PAN_SIGN)
    fwd_cm = x * math.cos(beta) + y * math.sin(beta)
    right_cm = -x * math.sin(beta) + y * math.cos(beta)
    tilt = math.radians(config.CAMERA_TILT_DEG)
    H = config.CAMERA_HEIGHT_CM
    # camera-frame components of the floor point relative to the lens
    z = fwd_cm * math.cos(tilt) + H * math.sin(tilt)
    yc_cm = -fwd_cm * math.sin(tilt) + H * math.cos(tilt)
    if z <= 1e-3:
        return None
    fx = (frame_w / 2.0) / math.tan(math.radians(config.CAMERA_HFOV_DEG) / 2.0)
    return frame_w / 2.0 + fx * right_cm / z, frame_h / 2.0 + fx * yc_cm / z
