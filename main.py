"""Direct-to-Cross (:8081) autonomous parking: spot X, steer toward it, stop on X."""

import logging
import math
from pathlib import Path
import threading
import time
from typing import Optional
import urllib.request
import warnings

import cv2
import numpy as np
from ultralytics import YOLO

from collect_data import open_camera
import config
from controller import ParkingController, ParkingState, clamp


class LatestFrameCapture:
    """Continuously drains a VideoCapture stream so callers always get the freshest frame."""

    def __init__(self, source, width: int, height: int) -> None:
        self._cap = open_camera(source, width, height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._width = width
        self._height = height
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while self._running:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue
            if frame.shape[1] != self._width or frame.shape[0] != self._height:
                frame = cv2.resize(frame, (self._width, self._height))
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    def read(self, min_seq: int = 0, timeout: float = 2.0) -> tuple[bool, Optional[np.ndarray]]:
        with self._cond:
            self._cond.wait_for(
                lambda: not self._running or (self._frame is not None and self._seq > min_seq),
                timeout=timeout,
            )
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.5)
        self._cap.release()


def load_parking_model() -> tuple[YOLO, bool]:
    """Load the custom parking model, or fall back to yolo26n.pt if missing."""
    custom_path = Path(config.MODEL_PATH)
    if custom_path.exists():
        return YOLO(str(custom_path)), False

    msg = (
        f"Custom model '{config.MODEL_PATH}' not found. "
        f"Falling back to '{config.FALLBACK_MODEL_PATH}' for camera/UI verification."
    )
    warnings.warn(msg, RuntimeWarning, stacklevel=2)
    logging.warning(msg)
    return YOLO(config.FALLBACK_MODEL_PATH), True


def extract_detections(result, names: dict[int, str]):
    """Split YOLO detections into target empty_spot boxes and other fallback boxes."""
    empty_spots: list[list[float]] = []
    other_boxes: list[tuple[list[float], str]] = []

    if result.boxes is None:
        return empty_spots, other_boxes

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = str(names.get(cls_id, cls_id))
        coords = [x1, y1, x2, y2, conf]

        if label.lower() == config.TARGET_CLASS_NAME.lower():
            empty_spots.append(coords)
        else:
            other_boxes.append((coords, label))

    return empty_spots, other_boxes


def is_in_cardboard(frame: np.ndarray, box: list[float]) -> bool:
    """Return True if the region surrounding box matches warm tan cardboard color."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    cy = (y1 + y2) / 2.0
    if cy < 0.08 * h:
        return False

    pad = 28
    ox1, oy1 = max(0, x1 - pad), max(0, y1 - pad)
    ox2, oy2 = min(w, x2 + pad), min(h, y2 + pad)

    ring_mask = np.zeros((h, w), dtype=np.uint8)
    ring_mask[oy1:oy2, ox1:ox2] = 1
    ring_mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 0

    pixels = frame[ring_mask == 1]
    if len(pixels) == 0:
        return False

    hsv_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h_ch, s_ch, v_ch = hsv_pixels[:, 0], hsv_pixels[:, 1], hsv_pixels[:, 2]
    cardboard = (
        (h_ch >= 8) & (h_ch <= 34) & (s_ch >= 20) & (s_ch <= 145) & (v_ch >= 75) & (v_ch <= 230)
    )
    return float(np.mean(cardboard)) >= 0.40


def filter_cardboard(
    frame: np.ndarray,
    spots: list[list[float]],
) -> tuple[list[list[float]], list[list[float]]]:
    """Split detections into cardboard-accepted and non-cardboard-rejected lists."""
    if not config.CARDBOARD_ONLY_FILTER:
        return spots, []
    accepted = [b for b in spots if is_in_cardboard(frame, b)]
    rejected = [b for b in spots if b not in accepted]
    return accepted, rejected


def match_nearest_box(
    boxes: list[list[float]],
    anchor_center: Optional[tuple[float, float]],
    max_jump_px: float,
) -> Optional[list[float]]:
    """Return the box closest to anchor_center within max_jump_px (or highest-conf if None)."""
    if not boxes:
        return None
    if anchor_center is None:
        return max(boxes, key=lambda b: b[4])

    ax, ay = anchor_center
    best_box: Optional[list[float]] = None
    best_dist = float("inf")
    for b in boxes:
        cx = (b[0] + b[2]) / 2.0
        cy = (b[1] + b[3]) / 2.0
        dist = math.hypot(cx - ax, cy - ay)
        if dist <= max_jump_px and dist < best_dist:
            best_dist = dist
            best_box = b
    return best_box


def compute_direct_steer(x_center: float) -> float:
    """Compute proportional steering directly toward the yellow X horizontal center."""
    error_x = x_center - (config.FRAME_WIDTH / 2.0)
    steer = clamp(
        config.DRIVE_TO_X_STEER_SIGN * error_x * config.DRIVE_TO_X_KP_STEER,
        -config.DRIVE_TO_X_MAX_STEER,
        config.DRIVE_TO_X_MAX_STEER,
    )
    if abs(steer) < config.STEER_DEADBAND:
        steer = 0.0
    return round(steer, 4)


def get_offline_pi_reason() -> Optional[str]:
    """Return None when Pi motor server and :8081 camera are reachable, else error text."""
    if config.CONTROL_MODE.upper() != "HTTP":
        return None

    urls = [
        f"http://{config.PI_IP}:{config.PI_HTTP_PORT}/auto_status",
        config.TOP_CAMERA_SNAPSHOT_URL,
    ]
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=2.5) as resp:
                if resp.status != 200:
                    return f"{url} -> HTTP {resp.status}"
        except Exception as exc:
            return f"{url} -> {exc}"
    return None


def wait_for_pi_online(window_name: str) -> bool:
    """Block until the Pi is reachable; return False if user presses Q."""
    reason = get_offline_pi_reason()
    if reason is None:
        return True

    logging.warning("Waiting for Raspberry Pi (%s): %s", config.PI_IP, reason)
    banner = np.full((120, 640, 3), (24, 24, 24), dtype=np.uint8)
    cv2.putText(
        banner,
        f"WAITING FOR PI ({config.PI_IP}) TO RECONNECT...",
        (35, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 200, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        banner,
        "Auto-retrying every 2s | Press [Q] to quit",
        (135, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )

    while get_offline_pi_reason() is not None:
        cv2.imshow(window_name, banner)
        deadline = time.monotonic() + config.RECONNECT_RETRY_SECONDS
        while time.monotonic() < deadline:
            if (cv2.waitKey(100) & 0xFF) in (ord("q"), ord("Q")):
                return False

    logging.info("Raspberry Pi is online! Starting Direct-to-Cross drive.")
    return True


def _pulse_move_and_pause(controller: ParkingController, steer: float, throttle: float) -> bool:
    """Pulse motors forward, then pause briefly while holding front steering angle."""
    move_until = time.monotonic() + config.PULSE_MOVE_SECONDS
    while time.monotonic() < move_until:
        controller._dispatch(steer=steer, throttle=throttle, state=ParkingState.ALIGNING)
        if (cv2.waitKey(35) & 0xFF) in (ord("q"), ord("Q")):
            controller._dispatch(steer=0.0, throttle=0.0, state=ParkingState.PARKED)
            return False

    pause_until = time.monotonic() + config.PULSE_PAUSE_SECONDS
    while time.monotonic() < pause_until:
        controller._dispatch(steer=steer, throttle=0.0, state=ParkingState.ALIGNING)
        if (cv2.waitKey(35) & 0xFF) in (ord("q"), ord("Q")):
            controller._dispatch(steer=0.0, throttle=0.0, state=ParkingState.PARKED)
            return False
    return True


def draw_hud(
    frame: np.ndarray,
    accepted: list[list[float]],
    rejected: list[list[float]],
    target_box: Optional[list[float]],
    phase_label: str,
    steer: float,
    throttle: float,
) -> None:
    """Draw bounding boxes, center line, stop line, and steering/throttle HUD."""
    h, w = frame.shape[:2]
    center_x = w // 2
    cv2.line(frame, (center_x, 0), (center_x, h), (90, 90, 90), 1)
    cv2.line(frame, (0, config.DRIVE_TO_X_STOP_Y2), (w, config.DRIVE_TO_X_STOP_Y2), (0, 140, 255), 2)
    cv2.putText(
        frame,
        f"STOP Y2={config.DRIVE_TO_X_STOP_Y2}",
        (8, config.DRIVE_TO_X_STOP_Y2 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 165, 255),
        1,
        cv2.LINE_AA,
    )

    for box in rejected:
        x1, y1, x2, y2, _ = box
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (80, 80, 220), 1)

    for box in accepted:
        x1, y1, x2, y2, conf = box
        is_target = target_box is not None and box == target_box
        color = (0, 255, 120) if is_target else (0, 200, 255)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 3 if is_target else 1)
        cv2.putText(
            frame,
            f"X {conf:.2f}",
            (int(x1), max(16, int(y1) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2 if is_target else 1,
            cv2.LINE_AA,
        )

    if target_box is not None:
        cx = int((target_box[0] + target_box[2]) / 2)
        cy = int((target_box[1] + target_box[3]) / 2)
        cv2.circle(frame, (cx, cy), 6, (0, 255, 255), -1)
        cv2.line(frame, (center_x, cy), (cx, cy), (0, 255, 255), 2)

    cv2.rectangle(frame, (0, 0), (w, 36), (20, 20, 20), -1)
    cv2.putText(
        frame,
        f"{phase_label} | STEER: {steer:+.2f} THROTTLE: {throttle:+.2f}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (100, 255, 160),
        2,
        cv2.LINE_AA,
    )


def run_drive_to_cross(
    model: YOLO,
    controller: ParkingController,
    window_name: str,
    anchor: Optional[tuple[float, float]] = None,
    anchor_radius_px: float = 220.0,
) -> tuple[bool, bool]:
    """Lock onto empty yellow X on :8081, steer toward it, and stop on top of it.

    If anchor (x, y pixel) is given, only crosses within anchor_radius_px of it are considered,
    so the car finishes on the slot the user chose instead of a neighbouring one.
    """
    cap = LatestFrameCapture(config.TOP_CAMERA_STREAM_URL, config.FRAME_WIDTH, config.FRAME_HEIGHT)
    phase = "SEARCHING"
    lock_streak = 0
    stop_streak = 0
    pending_anchor: Optional[tuple[float, float]] = None
    locked_anchor: Optional[tuple[float, float]] = None
    last_seen_time = time.monotonic()
    last_steer = 0.0
    after_seq = 0
    drive_deadline: Optional[float] = None
    settle_deadline: Optional[float] = None

    try:
        while True:
            ret, frame = cap.read(min_seq=after_seq if config.PULSE_MODE else 0)
            if not ret or frame is None:
                logging.warning("Camera (:8081) read failed.")
                return True, False

            res = model.predict(
                frame,
                imgsz=config.LIVE_IMGSZ,
                conf=config.CONF_THRESHOLD,
                verbose=False,
            )
            spots, _ = extract_detections(res[0], model.names)
            accepted, rejected = filter_cardboard(frame, spots)
            now = time.monotonic()

            target_box: Optional[list[float]] = None
            cmd_steer: Optional[float] = None

            if phase == "SEARCHING":
                controller._dispatch(steer=0.0, throttle=0.0, state=ParkingState.SEARCHING)
                pool = accepted
                if anchor is not None:
                    pool = [
                        b for b in accepted
                        if math.hypot((b[0] + b[2]) / 2.0 - anchor[0], (b[1] + b[3]) / 2.0 - anchor[1]) <= anchor_radius_px
                    ]
                candidate = max(pool, key=lambda b: b[3]) if pool else None
                if candidate is not None:
                    cx = (candidate[0] + candidate[2]) / 2.0
                    cy = (candidate[1] + candidate[3]) / 2.0
                    if (
                        pending_anchor is not None
                        and math.hypot(cx - pending_anchor[0], cy - pending_anchor[1]) <= config.MAX_LOCK_JUMP_PX
                    ):
                        lock_streak += 1
                    else:
                        lock_streak = 1
                    pending_anchor = (cx, cy)
                    target_box = candidate
                else:
                    lock_streak = 0
                    pending_anchor = None

                if lock_streak >= config.DRIVE_TO_X_LOCK_CONFIRM_FRAMES and target_box is not None:
                    phase = "DRIVE_TO_X"
                    locked_anchor = pending_anchor
                    last_seen_time = now
                    drive_deadline = now + config.DRIVE_TO_X_TIMEOUT_SECONDS
                    logging.info("Locked onto empty X! Driving toward cross.")
                else:
                    draw_hud(frame, accepted, rejected, target_box, "SEARCHING FOR X", 0.0, 0.0)

            if phase == "DRIVE_TO_X":
                assert drive_deadline is not None
                target_box = match_nearest_box(accepted, locked_anchor, config.MAX_LOCK_JUMP_PX)
                if target_box is not None:
                    cx = (target_box[0] + target_box[2]) / 2.0
                    cy = (target_box[1] + target_box[3]) / 2.0
                    locked_anchor = (cx, cy)
                    last_seen_time = now
                    steer = compute_direct_steer(cx)
                    last_steer = steer

                    if target_box[3] >= config.DRIVE_TO_X_STOP_Y2:
                        stop_streak += 1
                    else:
                        stop_streak = 0

                    if stop_streak >= config.DRIVE_TO_X_CONFIRM_FRAMES:
                        phase = "SETTLE_ON_X"
                        settle_deadline = now + config.DRIVE_TO_X_SETTLE_SECONDS
                        logging.info("Reached X bottom line! Rolling %.2fs to settle.", config.DRIVE_TO_X_SETTLE_SECONDS)
                    elif now >= drive_deadline:
                        controller._dispatch(steer=0.0, throttle=0.0, state=ParkingState.SEARCHING)
                        draw_hud(frame, accepted, rejected, target_box, "TIMEOUT - RETRYING", 0.0, 0.0)
                        cv2.imshow(window_name, frame)
                        return True, False
                    else:
                        cmd_steer = steer
                        draw_hud(
                            frame,
                            accepted,
                            rejected,
                            target_box,
                            "DRIVING TO CROSS [LOCKED]",
                            steer,
                            config.DRIVE_TO_X_THROTTLE,
                        )
                elif (now - last_seen_time) <= config.LOST_TARGET_GRACE_SECONDS:
                    cmd_steer = last_steer
                    draw_hud(
                        frame,
                        accepted,
                        rejected,
                        None,
                        "DRIVING TO CROSS (HOLD)",
                        last_steer,
                        config.DRIVE_TO_X_THROTTLE,
                    )
                else:
                    controller._dispatch(steer=0.0, throttle=0.0, state=ParkingState.SEARCHING)
                    draw_hud(frame, accepted, rejected, None, "LOST X - RETRYING", 0.0, 0.0)
                    cv2.imshow(window_name, frame)
                    logging.warning("Lost X while driving; retrying.")
                    return True, False

            if phase == "SETTLE_ON_X":
                assert settle_deadline is not None
                if now >= settle_deadline:
                    controller._dispatch(steer=0.0, throttle=0.0, state=ParkingState.PARKED)
                    draw_hud(frame, accepted, rejected, target_box, "PARKED ON CROSS!", 0.0, 0.0)
                    cv2.imshow(window_name, frame)
                    logging.info("Arrived on top of X (PARKED).")
                    return True, True

                controller._dispatch(steer=0.0, throttle=config.DRIVE_TO_X_THROTTLE, state=ParkingState.CREEPING)
                draw_hud(frame, accepted, rejected, target_box, "SETTLING ON X", 0.0, config.DRIVE_TO_X_THROTTLE)

            cv2.imshow(window_name, frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                controller._dispatch(steer=0.0, throttle=0.0, state=ParkingState.PARKED)
                return False, False

            if cmd_steer is not None:
                if config.PULSE_MODE:
                    if not _pulse_move_and_pause(controller, cmd_steer, config.DRIVE_TO_X_THROTTLE):
                        return False, False
                    after_seq = cap.seq
                else:
                    controller._dispatch(
                        steer=cmd_steer,
                        throttle=config.DRIVE_TO_X_THROTTLE,
                        state=ParkingState.ALIGNING,
                    )
                    after_seq = 0
    finally:
        cap.release()


def main() -> None:
    """Run Direct-to-Cross (:8081) parking loop with Pi reconnect support."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    model, _ = load_parking_model()
    controller = ParkingController()
    window_name = "RC Car Parking - Direct to Cross (:8081)"

    try:
        parked = False
        while True:
            if not parked:
                if not wait_for_pi_online(window_name):
                    break
                try:
                    keep_running, parked = run_drive_to_cross(model, controller, window_name)
                except Exception as exc:
                    logging.warning("Cycle interrupted (%s); waiting to recover...", exc)
                    keep_running, parked = True, False
                    if (cv2.waitKey(500) & 0xFF) in (ord("q"), ord("Q")):
                        break

                if not keep_running:
                    break

                if not parked and config.AUTO_CONTINUOUS_MODE:
                    if (cv2.waitKey(600) & 0xFF) in (ord("q"), ord("Q")):
                        break
                    continue

            key = cv2.waitKey(50) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("r"), ord("R"), ord(" ")):
                parked = False
    finally:
        controller._dispatch(steer=0.0, throttle=0.0, state=ParkingState.PARKED)
        controller.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
