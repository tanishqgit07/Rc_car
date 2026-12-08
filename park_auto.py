"""Auto-Park v2:  SCAN (left/front/right)  ->  CONFIRM slot  ->  PLAN path  ->  DRIVE  ->  PARK.

Run:   python park_auto.py                 (real car, Pi online)
       python park_auto.py --simulate      (no motor/pan commands are sent; camera still read)
       python park_auto.py --slot 2        (skip the prompt, e.g. for repeat tests)
Press Q in any OpenCV window to abort; motors are always stopped on exit.
"""

import argparse
import logging
import sys
from typing import Optional

import cv2
import numpy as np

import config
from controller import ParkingController, ParkingState
from geometry import car_frame_to_pixel
from planner import execute_plan, plan_path
from scan import MappedSlot, PiClient, ScanResult, make_yolo_detector, run_scan, save_scan
from slots import EMPTY, detect_slots

log = logging.getLogger("park_auto")


def build_summary_image(result: ScanResult) -> np.ndarray:
    """Tile the annotated frames (left -> right) and write a numbered legend on top."""
    tiles = [result.frames[a] for a in sorted(result.frames)]
    if not tiles:
        return np.full((120, 640, 3), 30, np.uint8)
    thumbs = [cv2.resize(t, (320, 240)) for t in tiles]
    cols = 3
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]
    grid = np.vstack(rows)
    bar = np.full((60, grid.shape[1], 3), 24, np.uint8)
    text = "  ".join(
        f"[{s.number}] {s.status} {s.range_cm:.0f}cm {s.bearing_deg:+.0f}deg" for s in result.slots
    ) or "No slots found"
    cv2.putText(bar, text, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 160), 2, cv2.LINE_AA)
    return np.vstack([bar, grid])


def print_slot_table(result: ScanResult) -> None:
    print("\n  #  status    range   bearing   (x fwd, y right) cm   conf")
    for s in result.slots:
        print(f"  {s.number}  {s.status:8s} {s.range_cm:5.0f}cm {s.bearing_deg:+6.1f}deg   "
              f"({s.x_cm:6.1f}, {s.y_cm:6.1f})        {s.conf:.2f}")
    print()


def ask_user(result: ScanResult, preset: Optional[int], window: str) -> Optional[MappedSlot]:
    """Show the scan, ask which free slot to use. Occupied slots can never be chosen."""
    free = result.free()
    if not free:
        print("No free slot found. Nothing to park in.")
        return None
    img = build_summary_image(result)
    cv2.imshow(window, img)
    cv2.waitKey(1)
    print_slot_table(result)
    valid = {s.number for s in free}
    if preset is not None:
        if preset not in valid:
            print(f"Slot {preset} is not free (free slots: {sorted(valid)}).")
            return None
        return result.by_number(preset)
    while True:
        cv2.waitKey(50)
        ans = input(f"Park in which slot? {sorted(valid)}  (q = cancel): ").strip().lower()
        if ans in ("q", "quit", ""):
            return None
        if ans.isdigit() and int(ans) in valid:
            return result.by_number(int(ans))
        if ans.isdigit() and result.by_number(int(ans)):
            print(f"Slot {ans} is OCCUPIED - choose a free one.")
        else:
            print("Invalid choice.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true", help="do not send pan/motor commands")
    ap.add_argument("--slot", type=int, help="pre-select slot number (skips prompt)")
    ap.add_argument("--no-yolo", action="store_true", help="colour detector only (no ultralytics)")
    ap.add_argument("--no-handoff", action="store_true", help="stop after open-loop path (skip camera fine-tune)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    if args.simulate:
        config.CONTROL_MODE = "SIMULATE"
    client = PiClient(simulate=args.simulate)
    controller = ParkingController(control_mode="SIMULATE" if args.simulate else config.CONTROL_MODE)
    window = "ParkAssist - scan result"

    detector = detect_slots
    yolo_model = None
    if not args.no_yolo:
        try:
            from main import load_parking_model
            yolo_model, _ = load_parking_model()
            detector = make_yolo_detector(yolo_model)
        except Exception as exc:  # ultralytics missing etc. -> colour detector still works
            log.warning("YOLO unavailable (%s); using colour detector only.", exc)

    aborted = {"q": False}

    def should_abort() -> bool:
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
            aborted["q"] = True
        return aborted["q"]

    try:
        # ---------------- 1. SCAN ----------------
        client.stop()
        log.info("Scanning %s ...", config.SCAN_PAN_ANGLES)
        result = run_scan(client.pan, client.grab, detector=detector,
                          on_angle=lambda a, f: (cv2.imshow(window, f), cv2.waitKey(1)))
        folder = save_scan(result)
        log.info("Scan saved to %s (%d slots)", folder, len(result.slots))

        # ---------------- 2. CONFIRM ----------------
        slot = ask_user(result, args.slot, window)
        if slot is None:
            return 0

        # ---------------- 3. PLAN ----------------
        plan = plan_path(slot.x_cm, slot.y_cm)
        print(f"\nTarget slot {slot.number}: x={slot.x_cm} cm, y={slot.y_cm} cm")
        if not plan.feasible:
            print("PLAN FAILED:", plan.reason)
            return 2
        print(f"First steering decision: {plan.first_steer_direction()}")
        for seg in plan.segments:
            print("  ", seg.describe())
        print(f"Predicted end pose (x, y, heading): {plan.final_pose}\n")
        if args.slot is None and input("Start driving? [y/N]: ").strip().lower() != "y":
            return 0

        # ---------------- 4. DRIVE ----------------
        def send(steer: float, throttle: float, state: str) -> None:
            controller._dispatch(steer=steer, throttle=throttle, state=state)

        ok = execute_plan(plan, send, should_abort=should_abort)
        if not ok:
            log.warning("Aborted by user.")
            return 1

        # ---------------- 5. FINE-TUNE ON THE CROSS ----------------
        if args.no_handoff or yolo_model is None:
            log.info("Open-loop path complete (no camera hand-off).")
            return 0
        from main import run_drive_to_cross
        px = car_frame_to_pixel(config.PLAN_STOP_SHORT_CM, 0.0, 90.0)
        anchor = (px[0], px[1]) if px else None
        client.pan(90)
        _, parked = run_drive_to_cross(yolo_model, controller, window, anchor=anchor)
        log.info("PARKED" if parked else "Could not confirm parking on the cross.")
        return 0 if parked else 3
    finally:
        controller._dispatch(steer=0.0, throttle=0.0, state=ParkingState.PARKED)
        controller.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
