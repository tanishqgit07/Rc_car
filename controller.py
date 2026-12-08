"""Autonomous parking state machine with target-locking on the center X mark."""

from dataclasses import dataclass
import http.client
import json
import logging
import math
import socket
import time
from typing import Optional, Sequence

import config


logger = logging.getLogger(__name__)


class ParkingState:
    """Discrete states for the autonomous parking sequence."""

    SEARCHING = "SEARCHING"
    ALIGNING = "ALIGNING"
    CREEPING = "CREEPING"
    PARKED = "PARKED"


@dataclass
class ControlStep:
    """Output of a single controller update cycle."""

    steer: float
    throttle: float
    state: str
    target_box: Optional[list[float]] = None
    error_x: Optional[float] = None
    locked: bool = False


def clamp(value: float, low: float, high: float) -> float:
    """Clamp a numeric value to the inclusive range [low, high]."""
    return max(low, min(high, value))


def box_center(box: Sequence[float]) -> tuple[float, float]:
    """Return the (cx, cy) center of a [x1, y1, x2, y2, ...] box."""
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


class ParkingController:
    """Locks onto a target empty spot X mark and computes steering/throttle commands."""

    def __init__(
        self,
        frame_width: int = config.FRAME_WIDTH,
        kp_steer: float = config.KP_STEER,
        base_throttle: float = config.BASE_THROTTLE,
        stop_y_threshold: int = config.STOP_Y_THRESHOLD,
        final_creep_seconds: float = config.FINAL_CREEP_SECONDS,
        steer_deadband: float = config.STEER_DEADBAND,
        lock_confirm_frames: int = config.LOCK_CONFIRM_FRAMES,
        stop_confirm_frames: int = config.STOP_CONFIRM_FRAMES,
        max_lock_jump_px: float = config.MAX_LOCK_JUMP_PX,
        lost_target_grace_seconds: float = config.LOST_TARGET_GRACE_SECONDS,
        control_mode: str = config.CONTROL_MODE,
        pi_ip: str = config.PI_IP,
        pi_port: int = config.PI_PORT,
        pi_http_port: int = getattr(config, "PI_HTTP_PORT", 5000),
        steer_full_angle_deg: float = getattr(config, "STEER_FULL_ANGLE_DEG", 45.0),
    ) -> None:
        self.frame_width = frame_width
        self.kp_steer = kp_steer
        self.base_throttle = base_throttle
        self.stop_y_threshold = stop_y_threshold
        self.final_creep_seconds = final_creep_seconds
        self.steer_deadband = steer_deadband
        self.lock_confirm_frames = max(1, lock_confirm_frames)
        self.stop_confirm_frames = max(1, stop_confirm_frames)
        self.max_lock_jump_px = max_lock_jump_px
        self.lost_target_grace_seconds = lost_target_grace_seconds
        self.steer_full_angle_deg = max(10.0, steer_full_angle_deg)

        self.control_mode = control_mode.upper()
        if self.control_mode not in {"SIMULATE", "UDP", "HTTP"}:
            raise ValueError(f"Unsupported CONTROL_MODE: {control_mode!r}")

        self.pi_ip = pi_ip
        self.pi_port = pi_port
        self.pi_http_port = pi_http_port
        self._sock: Optional[socket.socket] = None
        self._http_conn: Optional[http.client.HTTPConnection] = None
        if self.control_mode == "UDP":
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            logger.info("UDP control active -> %s:%s", self.pi_ip, self.pi_port)
        elif self.control_mode == "HTTP":
            self._http_conn = http.client.HTTPConnection(self.pi_ip, self.pi_http_port, timeout=1.0)
            logger.info("HTTP control active -> http://%s:%s/auto", self.pi_ip, self.pi_http_port)
        else:
            logger.info("SIMULATE control active (no commands sent to Pi)")

        self.state = ParkingState.SEARCHING
        self._creep_start_time: Optional[float] = None
        self._pending_center: Optional[tuple[float, float]] = None
        self._lock_streak = 0
        self._locked_center: Optional[tuple[float, float]] = None
        self._stop_streak = 0
        self._last_seen_time = 0.0
        self._last_steer = 0.0
        self._camera_angle = 90.0

    def reset(self) -> None:
        """Reset the state machine and clear any locked target."""
        self.state = ParkingState.SEARCHING
        self._creep_start_time = None
        self._pending_center = None
        self._lock_streak = 0
        self._locked_center = None
        self._stop_streak = 0
        self._last_seen_time = 0.0
        self._last_steer = 0.0
        self._camera_angle = 90.0

    def close(self) -> None:
        """Release any open UDP or HTTP transport resources."""
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        if self._http_conn is not None:
            self._http_conn.close()
            self._http_conn = None

    def select_target(self, detections: Sequence[Sequence[float]]) -> Optional[list[float]]:
        """Choose the best [x1, y1, x2, y2, conf] spot, prioritizing largest y2 and center alignment."""
        if not detections:
            return None

        frame_center_x = self.frame_width / 2.0

        def score(box: Sequence[float]) -> float:
            x1, _, x2, y2, _ = box
            box_center_x = (x1 + x2) / 2.0
            return float(y2) - 0.25 * abs(box_center_x - frame_center_x)

        best = max(detections, key=score)
        return [float(v) for v in best]

    def _match_locked(self, detections: Sequence[Sequence[float]]) -> Optional[list[float]]:
        """Return the detection closest to the locked target within max_lock_jump_px."""
        if self._locked_center is None or not detections:
            return None

        lx, ly = self._locked_center
        best_box: Optional[Sequence[float]] = None
        best_dist = float("inf")
        for box in detections:
            cx, cy = box_center(box)
            dist = math.hypot(cx - lx, cy - ly)
            if dist <= self.max_lock_jump_px and dist < best_dist:
                best_dist = dist
                best_box = box
        return [float(v) for v in best_box] if best_box is not None else None

    def _compute_steer(self, box: Sequence[float]) -> tuple[float, float]:
        """Combine camera pan angle offset with image error_x for car steering."""
        spot_center_x = (box[0] + box[2]) / 2.0
        error_x = spot_center_x - (self.frame_width / 2.0)
        cam_steer = (self._camera_angle - 90.0) / self.steer_full_angle_deg
        img_steer = error_x * self.kp_steer
        steer = clamp(cam_steer + img_steer, -1.0, 1.0)
        if abs(steer) < self.steer_deadband:
            steer = 0.0
        return steer, error_x

    def update(
        self,
        detections: Sequence[Sequence[float]],
        now: Optional[float] = None,
    ) -> ControlStep:
        """Advance the Lock-and-Park state machine and dispatch the resulting command."""
        timestamp = time.monotonic() if now is None else now
        steer = 0.0
        throttle = 0.0
        target: Optional[list[float]] = None
        error_x: Optional[float] = None

        if self.state == ParkingState.PARKED:
            steer = 0.0
            throttle = 0.0
        elif self.state == ParkingState.CREEPING:
            assert self._creep_start_time is not None
            if (timestamp - self._creep_start_time) >= self.final_creep_seconds:
                self.state = ParkingState.PARKED
                steer = 0.0
                throttle = 0.0
            else:
                steer = 0.0
                throttle = self.base_throttle * 0.7
        elif self.state == ParkingState.ALIGNING:
            target = self._match_locked(detections)
            if target is not None:
                self._locked_center = box_center(target)
                self._last_seen_time = timestamp
                steer, error_x = self._compute_steer(target)
                self._last_steer = steer

                if target[3] >= self.stop_y_threshold:
                    self._stop_streak += 1
                else:
                    self._stop_streak = 0

                if self._stop_streak >= self.stop_confirm_frames:
                    self.state = ParkingState.CREEPING
                    self._creep_start_time = timestamp
                    steer = 0.0
                    throttle = self.base_throttle * 0.7
                else:
                    throttle = self.base_throttle
            elif (timestamp - self._last_seen_time) <= self.lost_target_grace_seconds:
                self._stop_streak = 0
                steer = self._last_steer
                throttle = self.base_throttle
            else:
                self.reset()
        else:
            # SEARCHING: confirm consistent detections before locking onto the target X.
            candidate = self.select_target(detections)
            if candidate is None:
                self._pending_center = None
                self._lock_streak = 0
            else:
                cx, cy = box_center(candidate)
                if (
                    self._pending_center is not None
                    and math.hypot(cx - self._pending_center[0], cy - self._pending_center[1])
                    <= self.max_lock_jump_px
                ):
                    self._lock_streak += 1
                else:
                    self._lock_streak = 1
                self._pending_center = (cx, cy)

                if self._lock_streak >= self.lock_confirm_frames:
                    target = candidate
                    self._locked_center = (cx, cy)
                    self._last_seen_time = timestamp
                    self._pending_center = None
                    steer, error_x = self._compute_steer(target)
                    self._last_steer = steer
                    if target[3] >= self.stop_y_threshold and self.stop_confirm_frames == 1:
                        self.state = ParkingState.CREEPING
                        self._creep_start_time = timestamp
                        steer = 0.0
                        throttle = self.base_throttle * 0.7
                    else:
                        self.state = ParkingState.ALIGNING
                        self._stop_streak = 1 if target[3] >= self.stop_y_threshold else 0
                        throttle = self.base_throttle

        error_x_norm = 0.0
        if error_x is not None and self.frame_width > 0:
            error_x_norm = clamp(error_x / (self.frame_width / 2.0), -1.0, 1.0)

        self._dispatch(steer=steer, throttle=throttle, state=self.state, error_x_norm=error_x_norm)
        return ControlStep(
            steer=round(steer, 4),
            throttle=round(throttle, 4),
            state=self.state,
            target_box=target,
            error_x=round(error_x, 2) if error_x is not None else None,
            locked=self._locked_center is not None and self.state in (
                ParkingState.ALIGNING,
                ParkingState.CREEPING,
            ),
        )

    def _dispatch(
        self,
        steer: float,
        throttle: float,
        state: str,
        error_x_norm: float = 0.0,
    ) -> None:
        """Send JSON command over UDP/HTTP or log it in SIMULATE mode."""
        payload = {
            "steer": round(float(steer), 4),
            "throttle": round(float(throttle), 4),
            "state": state,
            "error_x_norm": round(float(error_x_norm), 4),
        }
        encoded = json.dumps(payload)

        if self.control_mode == "UDP" and self._sock is not None:
            self._sock.sendto(encoded.encode("utf-8"), (self.pi_ip, self.pi_port))
        elif self.control_mode == "HTTP":
            self._send_http(encoded)
        else:
            logger.info("SIMULATE CMD: %s", encoded)

    def _send_http(self, encoded_json: str) -> None:
        """POST autonomous command JSON over a keep-alive HTTP connection."""
        headers = {"Content-Type": "application/json"}
        for attempt in range(2):
            try:
                if self._http_conn is None:
                    self._http_conn = http.client.HTTPConnection(
                        self.pi_ip, self.pi_http_port, timeout=1.0
                    )
                self._http_conn.request("POST", "/auto", body=encoded_json, headers=headers)
                resp = self._http_conn.getresponse()
                body = resp.read()
                if resp.status == 200 and body:
                    data = json.loads(body.decode("utf-8"))
                    if "camera_angle" in data:
                        self._camera_angle = float(data["camera_angle"])
                return
            except Exception as exc:
                if self._http_conn is not None:
                    self._http_conn.close()
                    self._http_conn = None
                if attempt == 1:
                    logger.warning("HTTP control send failed: %s", exc)
