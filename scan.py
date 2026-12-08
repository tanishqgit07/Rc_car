"""Sweep the pan servo left -> front -> right, find slots, and build a numbered slot map."""

from dataclasses import dataclass, field
import json
import logging
import math
import os
import time
import urllib.request
from datetime import datetime
from typing import Callable, Optional

import cv2
import numpy as np

import config
from geometry import pixel_to_car_frame
from slots import EMPTY, OCCUPIED, SlotDetection, detect_slots, draw_slots, touches_border

log = logging.getLogger(__name__)


@dataclass
class MappedSlot:
    """A slot located on the floor in car-frame centimetres."""

    x_cm: float
    y_cm: float
    status: str
    conf: float
    pan_angle: float
    box: tuple
    number: int = 0

    @property
    def range_cm(self) -> float:
        return math.hypot(self.x_cm, self.y_cm)

    @property
    def bearing_deg(self) -> float:
        """Positive = to the right of the car's heading."""
        return math.degrees(math.atan2(self.y_cm, self.x_cm))

    def to_dict(self) -> dict:
        return {
            "number": self.number, "status": self.status, "conf": self.conf,
            "x_cm": self.x_cm, "y_cm": self.y_cm,
            "range_cm": round(self.range_cm, 1), "bearing_deg": round(self.bearing_deg, 1),
            "pan_angle": self.pan_angle,
        }


@dataclass
class ScanResult:
    slots: list[MappedSlot] = field(default_factory=list)
    frames: dict = field(default_factory=dict)  # pan angle -> annotated frame

    def free(self) -> list[MappedSlot]:
        return [s for s in self.slots if s.status == EMPTY]

    def by_number(self, n: int) -> Optional[MappedSlot]:
        return next((s for s in self.slots if s.number == n), None)


class PiClient:
    """Thin HTTP client for the Pi: pan servo, snapshots, motor stop."""

    def __init__(self, pi_ip: str = config.PI_IP, port: int = config.PI_HTTP_PORT,
                 snapshot_url: str = config.TOP_CAMERA_SNAPSHOT_URL, simulate: bool = False) -> None:
        self.base = f"http://{pi_ip}:{port}"
        self.snapshot_url = snapshot_url
        self.simulate = simulate

    def _post(self, path: str, payload: dict) -> None:
        if self.simulate:
            log.info("SIMULATE POST %s %s", path, payload)
            return
        req = urllib.request.Request(self.base + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=3.0).read()

    def pan(self, angle: float) -> None:
        self._post("/camera/pan", {"angle": float(angle)})

    def stop(self) -> None:
        self._post("/auto", {"steer": 0.0, "throttle": 0.0, "state": "SEARCHING"})

    def grab(self) -> Optional[np.ndarray]:
        try:
            with urllib.request.urlopen(self.snapshot_url, timeout=3.0) as resp:
                data = np.frombuffer(resp.read(), dtype=np.uint8)
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception as exc:
            log.warning("Snapshot failed: %s", exc)
            return None
        if frame is not None and (frame.shape[1], frame.shape[0]) != (config.FRAME_WIDTH, config.FRAME_HEIGHT):
            frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
        return frame


def merge_slots(found: list[MappedSlot], radius: float = config.SCAN_MERGE_RADIUS_CM) -> list[MappedSlot]:
    """Merge duplicates seen from overlapping pan angles. Any OCCUPIED sighting wins (safe side)."""
    merged: list[MappedSlot] = []
    for s in sorted(found, key=lambda m: -m.conf):
        twin = next((m for m in merged if math.hypot(m.x_cm - s.x_cm, m.y_cm - s.y_cm) <= radius), None)
        if twin is None:
            merged.append(s)
        elif s.status == OCCUPIED:
            twin.status = OCCUPIED
    return merged


def number_slots(slots: list[MappedSlot]) -> list[MappedSlot]:
    """Number left -> right by bearing (slot 1 = left-most)."""
    ordered = sorted(slots, key=lambda m: m.bearing_deg)
    for i, s in enumerate(ordered, start=1):
        s.number = i
    return ordered


def map_detections(dets: list[SlotDetection], pan_angle: float, frame_shape) -> list[MappedSlot]:
    mapped = []
    for d in dets:
        if touches_border(d, frame_shape):
            continue
        u, v = d.center
        pos = pixel_to_car_frame(u, v, pan_angle, frame_shape[1], frame_shape[0])
        if pos is None:
            continue
        mapped.append(MappedSlot(pos[0], pos[1], d.status, d.conf, pan_angle, d.box))
    return mapped


def run_scan(
    pan: Callable[[float], None],
    grab: Callable[[], Optional[np.ndarray]],
    detect: Callable[[np.ndarray], list[SlotDetection]] = detect_slots,
    angles=None,
    settle: float = config.SCAN_SETTLE_SECONDS,
    frames_per_angle: int = config.SCAN_FRAMES_PER_ANGLE,
    on_angle: Optional[Callable[[float, np.ndarray], None]] = None,
) -> ScanResult:
    """Pan through angles, detect at each, return a merged, numbered slot map."""
    angles = list(angles if angles is not None else config.SCAN_PAN_ANGLES)
    result = ScanResult()
    raw: list[MappedSlot] = []
    try:
        for angle in angles:
            pan(angle)
            time.sleep(settle)
            best_frame, best_dets = None, []
            for _ in range(max(1, frames_per_angle)):
                frame = grab()
                if frame is None:
                    continue
                dets = detect(frame)
                if best_frame is None or len(dets) > len(best_dets):
                    best_frame, best_dets = frame, dets
            if best_frame is None:
                log.warning("No frame at pan %s; skipping angle", angle)
                continue
            raw.extend(map_detections(best_dets, angle, best_frame.shape))
            result.frames[angle] = draw_slots(best_frame, best_dets)
            if on_angle:
                on_angle(angle, result.frames[angle])
    finally:
        pan(90)  # always return the camera to face forward
    result.slots = number_slots(merge_slots(raw))
    return result


def save_scan(result: ScanResult, directory: str = config.SCAN_SAVE_DIR) -> str:
    """Write annotated frames + slots.json so a scan can be inspected afterwards."""
    folder = os.path.join(directory, datetime.now().strftime("scan_%Y%m%d_%H%M%S"))
    os.makedirs(folder, exist_ok=True)
    for angle, img in result.frames.items():
        cv2.imwrite(os.path.join(folder, f"pan_{int(angle):03d}.jpg"), img)
    with open(os.path.join(folder, "slots.json"), "w") as fh:
        json.dump([s.to_dict() for s in result.slots], fh, indent=2)
    return folder


def make_yolo_detector(model) -> Callable[[np.ndarray], list[SlotDetection]]:
    """Wrap an ultralytics model so its 'empty_spot' boxes reinforce the colour detector."""
    def _detect(frame: np.ndarray) -> list[SlotDetection]:
        res = model.predict(frame, imgsz=config.LIVE_IMGSZ, conf=config.CONF_THRESHOLD, verbose=False)
        boxes = []
        for b in (res[0].boxes or []):
            if str(model.names.get(int(b.cls[0]), "")).lower() == config.TARGET_CLASS_NAME.lower():
                boxes.append([*b.xyxy[0].tolist(), float(b.conf[0])])
        return detect_slots(frame, boxes)
    return _detect
