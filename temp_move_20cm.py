"""Temporary calibration script to move the RC car straight forward by 20 cm.

Delete this file once 20 cm travel speed is calibrated and verified.
"""

import argparse
import http.client
import json
import math
import time
from typing import Optional

import config


# Physical kinematics provided for the 2WD Ackermann chassis
WHEELBASE_CM = 12.5
MIN_TURN_RADIUS_CM = 14.0  # 13-15 cm turning circle/radius on smart car chassis
WHEEL_DIAMETER_CM = 6.5
WHEEL_CIRCUMFERENCE_CM = math.pi * WHEEL_DIAMETER_CM  # ~20.42 cm per revolution
TARGET_DISTANCE_CM = 20.0
TARGET_WHEEL_REVS = TARGET_DISTANCE_CM / WHEEL_CIRCUMFERENCE_CM  # ~0.98 revs

# Calibrated from 16.0 cm / 0.571 s = 28.0 cm/s on cardboard at throttle=1.0
DEFAULT_SPEED_CM_PER_SEC = 28.0
DRIVE_THROTTLE = 1.0


def send_auto(conn: http.client.HTTPConnection, steer: float, throttle: float, state: str) -> None:
    """Send a single motor command to the Raspberry Pi /auto endpoint."""
    body = json.dumps({"steer": steer, "throttle": throttle, "state": state})
    conn.request("POST", "/auto", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    resp.read()


def move_distance(
    distance_cm: float,
    speed_cm_s: float,
    duration_override: Optional[float] = None,
    dry_run: bool = False,
) -> None:
    """Drive straight forward for the calculated duration to travel distance_cm."""
    duration = duration_override if duration_override is not None else (distance_cm / speed_cm_s)
    revs = distance_cm / WHEEL_CIRCUMFERENCE_CM

    print(f"Chassis specs : wheelbase={WHEELBASE_CM} cm, min_turn={MIN_TURN_RADIUS_CM} cm")
    print(f"Rear tire     : diameter={WHEEL_DIAMETER_CM} cm, circumference={WHEEL_CIRCUMFERENCE_CM:.2f} cm/rev")
    print(f"Target move   : {distance_cm:.1f} cm ({revs:.3f} wheel revolutions)")
    print(f"Drive timing  : {duration:.3f} s at throttle={DRIVE_THROTTLE:.2f} (assumed {speed_cm_s:.1f} cm/s)")

    if dry_run:
        print("[DRY RUN] No motor commands sent.")
        return

    conn = http.client.HTTPConnection(config.PI_IP, config.PI_HTTP_PORT, timeout=3.0)
    try:
        # Preflight check so Wi-Fi ARP wake-up completes before timing the move
        conn.request("GET", "/auto_status")
        conn.getresponse().read()

        # Center steering first and make sure motors start stopped
        send_auto(conn, 0.0, 0.0, "SEARCHING")
        time.sleep(0.15)

        start = time.monotonic()
        while (time.monotonic() - start) < duration:
            send_auto(conn, 0.0, DRIVE_THROTTLE, "ALIGNING")
            time.sleep(0.05)

        # Send stop twice to guarantee clean stop
        send_auto(conn, 0.0, 0.0, "PARKED")
        send_auto(conn, 0.0, 0.0, "PARKED")
        elapsed = time.monotonic() - start
        print(f"Stopped after {elapsed:.3f} s.")
        print(
            f"Calibration tip: measure actual cm traveled (d). "
            f"Next run: python temp_move_20cm.py --speed <d/{elapsed:.3f}>"
        )
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Move RC car straight by 20 cm (temporary calibration).")
    parser.add_argument("--distance", type=float, default=TARGET_DISTANCE_CM, help="Target distance in cm")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED_CM_PER_SEC, help="Estimated car speed (cm/s)")
    parser.add_argument("--time", type=float, default=None, help="Override exact drive duration in seconds")
    parser.add_argument("--dry-run", action="store_true", help="Print math/timing without moving motors")
    args = parser.parse_args()

    move_distance(
        distance_cm=args.distance,
        speed_cm_s=args.speed,
        duration_override=args.time,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
