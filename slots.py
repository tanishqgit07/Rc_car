"""Parking-slot detection: yellow cross inside black tape on a cardboard floor.

A slot is reported as EMPTY when its yellow cross is visible, black tape surrounds it
and nothing foreign sits inside the bay. It is reported as OCCUPIED when the cross is
(partly) visible but an object fills the bay. A slot whose cross is fully hidden is
never reported, so it can never be offered to the user as free.
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

import config

EMPTY = "EMPTY"
OCCUPIED = "OCCUPIED"

# Cardboard floor colour (same band used by main.is_in_cardboard).
_FLOOR_LOW = (8, 20, 75)
_FLOOR_HIGH = (34, 145, 230)


@dataclass
class SlotDetection:
    """One slot seen in one frame (pixel space)."""

    box: tuple[float, float, float, float]  # x1, y1, x2, y2 of the yellow cross
    conf: float
    status: str
    tape_sides: int = 0
    obstacle_fraction: float = 0.0
    from_yolo: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Point where the cross touches the floor nearest the camera (used for ranging)."""
        return ((self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0)


def yellow_mask(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(config.YELLOW_HSV_LOW), np.array(config.YELLOW_HSV_HIGH))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def find_yellow_crosses(frame_bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
    """Return [x1, y1, x2, y2, score] for each blob that looks like a cross."""
    mask = yellow_mask(frame_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < config.CROSS_MIN_AREA_PX or area > config.CROSS_MAX_AREA_PX:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if h == 0 or not (0.4 <= w / h <= 2.5):
            continue
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area <= 0:
            continue
        solidity = area / hull_area
        if solidity > config.CROSS_MAX_SOLIDITY:  # filled blob (e.g. yellow object), not a cross
            continue
        found.append((float(x), float(y), float(x + w), float(y + h), round(1.0 - solidity, 3)))
    return found


def _window(frame_shape, box, scale):
    h, w = frame_shape[:2]
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    half = max(box[2] - box[0], box[3] - box[1]) * scale / 2.0
    return (
        int(max(0, cx - half)), int(max(0, cy - half)),
        int(min(w, cx + half)), int(min(h, cy + half)),
    )


def tape_sides(frame_bgr: np.ndarray, box) -> int:
    """Count how many of the 4 sides of the slot window contain black tape."""
    x1, y1, x2, y2 = _window(frame_bgr.shape, box, config.SLOT_WINDOW_SCALE)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 0
    v = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)[:, :, 2]
    black = v < config.BLACK_V_MAX
    h, w = black.shape
    t = max(2, int(0.2 * min(h, w)))
    bands = (black[:, :t], black[:, w - t:], black[:t, :], black[h - t:, :])
    return sum(1 for b in bands if b.mean() >= config.TAPE_MIN_FRACTION)


def obstacle_fraction(frame_bgr: np.ndarray, box) -> float:
    """Fraction of bay-interior pixels that are not floor, yellow cross or black tape."""
    x1, y1, x2, y2 = _window(frame_bgr.shape, box, config.SLOT_WINDOW_SCALE * 0.8)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 0.0
    roi = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    floor = cv2.inRange(hsv, np.array(_FLOOR_LOW), np.array(_FLOOR_HIGH)) > 0
    yellow = cv2.inRange(hsv, np.array(config.YELLOW_HSV_LOW), np.array(config.YELLOW_HSV_HIGH)) > 0
    black = hsv[:, :, 2] < config.BLACK_V_MAX
    return float(1.0 - (floor | yellow | black).mean())


def _iou_center(box, other) -> bool:
    cx, cy = (other[0] + other[2]) / 2.0, (other[1] + other[3]) / 2.0
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def detect_slots(
    frame_bgr: np.ndarray,
    yolo_boxes: Optional[Sequence[Sequence[float]]] = None,
) -> list[SlotDetection]:
    """Detect slots in one frame. yolo_boxes = [x1, y1, x2, y2, conf] of 'empty_spot'."""
    yolo_boxes = list(yolo_boxes or [])
    slots: list[SlotDetection] = []
    for x1, y1, x2, y2, score in find_yellow_crosses(frame_bgr):
        box = (x1, y1, x2, y2)
        sides = tape_sides(frame_bgr, box)
        if sides < config.TAPE_MIN_SIDES:
            continue  # yellow thing outside a taped bay -> not a slot
        obs = obstacle_fraction(frame_bgr, box)
        conf = min(1.0, 0.5 + score)
        from_yolo = False
        for yb in yolo_boxes:
            if _iou_center(box, yb) or _iou_center(yb[:4], box):
                conf = max(conf, float(yb[4]))
                from_yolo = True
        status = OCCUPIED if obs > config.OBSTACLE_MAX_FRACTION else EMPTY
        slots.append(SlotDetection(box, round(conf, 3), status, sides, round(obs, 3), from_yolo))
    return slots


def touches_border(slot: SlotDetection, frame_shape) -> bool:
    h, w = frame_shape[:2]
    m = config.SCAN_EDGE_MARGIN_PX
    x1, y1, x2, y2 = slot.box
    return x1 < m or y1 < m or x2 > w - m or y2 > h - m


def draw_slots(frame: np.ndarray, slots: Sequence[SlotDetection], labels: Optional[Sequence[str]] = None) -> np.ndarray:
    out = frame.copy()
    for i, s in enumerate(slots):
        color = (0, 220, 0) if s.status == EMPTY else (0, 0, 230)
        x1, y1, x2, y2 = [int(v) for v in s.box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = labels[i] if labels else s.status
        cv2.putText(out, text, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return out
