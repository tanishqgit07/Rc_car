"""Path planning for an Ackermann (steering-servo) car.

Car frame: x forward (cm), y right (cm), heading theta clockwise from +x (right turn = +).
Goal: reach (target_x, target_y) with heading 0, i.e. facing straight down the bay.

Strategy (arc - straight - arc - straight):
  1. [optional] reverse straight to gain room,
  2. arc toward the slot side at full lock (radius = MIN_TURN_RADIUS_CM),
  3. straight diagonal,
  4. arc back the other way to straighten out,
  5. final straight run, handed to the camera for visual fine-tuning.
The gentlest turn angle that still leaves PLAN_MIN_FINAL_STRAIGHT_CM is chosen.
"""

from dataclasses import dataclass
import math
import time
from typing import Callable, Optional

import config

STRAIGHT_TOL_CM = 1.5


@dataclass
class Segment:
    kind: str          # "reverse" | "arc" | "straight"
    steer: float       # -1 = full left, +1 = full right
    throttle: float    # negative = reverse
    length_cm: float
    angle_deg: float   # signed turn (+ right), 0 for straights
    duration_s: float

    def describe(self) -> str:
        side = "RIGHT" if self.steer > 0 else "LEFT" if self.steer < 0 else "CENTER"
        return (f"{self.kind.upper():8s} steer={side:6s} {self.length_cm:6.1f} cm "
                f"turn={self.angle_deg:+6.1f} deg  {self.duration_s:.2f}s")


@dataclass
class Plan:
    feasible: bool
    segments: list[Segment]
    reason: str = ""
    final_pose: Optional[tuple[float, float, float]] = None

    def first_steer_direction(self) -> str:
        """Human-readable first steering decision (LEFT / RIGHT / STRAIGHT)."""
        for s in self.segments:
            if s.kind == "arc":
                return "RIGHT" if s.steer > 0 else "LEFT"
        return "STRAIGHT"


def _straight(length: float, reverse: bool = False) -> Segment:
    return Segment("reverse" if reverse else "straight", 0.0,
                   -config.PLAN_THROTTLE if reverse else config.PLAN_THROTTLE,
                   length, 0.0, length / config.SPEED_CM_PER_SEC)


def _arc(sign: int, phi_deg: float) -> Segment:
    length = math.radians(phi_deg) * config.MIN_TURN_RADIUS_CM
    speed = config.SPEED_CM_PER_SEC * config.ARC_SPEED_FACTOR
    return Segment("arc", float(sign), config.PLAN_THROTTLE, length, sign * phi_deg, length / speed)


def simulate(segments: list[Segment], start=(0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    """Ideal-kinematics end pose (x, y, theta_deg) of a plan."""
    x, y, th = start[0], start[1], math.radians(start[2])
    R = config.MIN_TURN_RADIUS_CM
    for seg in segments:
        if seg.kind == "arc":
            s = 1 if seg.steer > 0 else -1
            phi = math.radians(abs(seg.angle_deg))
            x += s * R * (math.sin(th + s * phi) - math.sin(th))
            y -= s * R * (math.cos(th + s * phi) - math.cos(th))
            th += s * phi
        else:
            d = -seg.length_cm if seg.kind == "reverse" else seg.length_cm
            x += d * math.cos(th)
            y += d * math.sin(th)
    return round(x, 2), round(y, 2), round(math.degrees(th), 2)


def plan_path(slot_x: float, slot_y: float) -> Plan:
    """Plan from the car origin (heading 0) to just short of the slot cross."""
    tx = slot_x - config.PLAN_STOP_SHORT_CM
    ty = slot_y
    R = config.MIN_TURN_RADIUS_CM
    min_final = config.PLAN_MIN_FINAL_STRAIGHT_CM

    if tx <= 0:
        return Plan(False, [], f"Slot is beside/behind the car (x={slot_x:.0f} cm); reposition the car.")

    back = 0.0
    while back <= config.PLAN_MAX_REVERSE_CM + 1e-9:
        X = tx + back
        prefix = [_straight(back, reverse=True)] if back > 0 else []

        if abs(ty) <= STRAIGHT_TOL_CM:
            return _finish(prefix + [_straight(X)], tx, ty)

        sign = 1 if ty > 0 else -1
        for phi in range(config.PLAN_MIN_ARC_DEG, 71):
            c, s_ = math.cos(math.radians(phi)), math.sin(math.radians(phi))
            L = (abs(ty) - 2 * R * (1 - c)) / s_
            if L < 0:
                continue
            S = X - 2 * R * s_ - L * c
            if S >= min_final:
                segs = prefix + [_arc(sign, phi)]
                if L > 0.5:
                    segs.append(_straight(L))
                segs += [_arc(-sign, phi), _straight(S)]
                return _finish(segs, tx, ty)
        back += 5.0
    return Plan(False, [], "Slot too close/too far sideways for the turning circle, even after backing up.")


def _finish(segs: list[Segment], tx: float, ty: float) -> Plan:
    pose = simulate(segs)
    err = math.hypot(pose[0] - tx, pose[1] - ty)
    if err > 2.0 or abs(pose[2]) > 1.0:
        return Plan(False, segs, f"Internal plan error: ends at {pose}, wanted ({tx:.1f}, {ty:.1f}, 0)", pose)
    return Plan(True, segs, "", pose)


def execute_plan(
    plan: Plan,
    send: Callable[[float, float, str], None],
    should_abort: Callable[[], bool] = lambda: False,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Run a plan open-loop. send(steer, throttle, state). Returns False if aborted.

    Commands are re-sent every SEGMENT_COMMAND_PERIOD so the Pi's 0.7 s safety watchdog never
    trips mid-segment; the steering servo is pre-positioned with the wheels stopped.
    """
    period = config.SEGMENT_COMMAND_PERIOD
    try:
        for seg in plan.segments:
            send(seg.steer, 0.0, "ALIGNING")        # turn the front wheels first, wheels stopped
            sleep(0.3)
            end = clock() + seg.duration_s
            while clock() < end:
                if should_abort():
                    return False
                send(seg.steer, seg.throttle, "ALIGNING")
                sleep(period)
            send(seg.steer, 0.0, "ALIGNING")
            sleep(0.15)
        return True
    finally:
        send(0.0, 0.0, "SEARCHING")                  # SEARCHING = Pi stops motors + centres steering
