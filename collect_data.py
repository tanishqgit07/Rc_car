"""Dataset capture utility for collecting raw parking spot images."""

from datetime import datetime
from pathlib import Path
import sys
import time

import cv2

import config


STATUS_BAR_HEIGHT = 38


def count_existing_images(output_dir: Path) -> int:
    """Count existing JPG images in the output directory."""
    return len(list(output_dir.glob("*.jpg")))


def save_raw_frame(frame, output_dir: Path) -> Path:
    """Save an unannotated frame with a timestamped filename."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filepath = output_dir / f"frame_{timestamp}.jpg"
    cv2.imwrite(str(filepath), frame)
    return filepath


def build_display_frame(frame, saved_count: int, auto_capture: bool, flash_until: float):
    """Render a top status bar outside the frame so parking spots remain unobstructed."""
    display = cv2.copyMakeBorder(
        frame,
        STATUS_BAR_HEIGHT,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )

    auto_label = "ON" if auto_capture else "OFF"
    auto_color = (80, 220, 100) if auto_capture else (140, 140, 140)

    cv2.putText(
        display,
        f"Saved: {saved_count}",
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        display,
        f"Auto-Capture: {auto_label}",
        (145, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        auto_color,
        2 if auto_capture else 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        display,
        "[SPACE] Save  [A] Auto  [Q] Quit",
        (360, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    if time.monotonic() < flash_until:
        cv2.circle(display, (335, 19), 6, (80, 220, 100), -1)

    return display


def open_camera(source, width: int, height: int) -> cv2.VideoCapture:
    """Open the configured video source and set the requested resolution."""
    if isinstance(source, int) and sys.platform.startswith("win"):
        # Use DirectShow on Windows to avoid MSMF streaming errors (-1072875772) on USB webcams.
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera source: {source!r}")

    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main() -> None:
    """Run the interactive webcam capture loop."""
    output_dir = Path(config.RAW_DATASET_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_count = count_existing_images(output_dir)
    auto_capture = False
    last_auto_save = 0.0
    flash_until = 0.0

    source = getattr(config, "TOP_CAMERA_STREAM_URL", config.CAMERA_SOURCE)
    cap = open_camera(source, config.FRAME_WIDTH, config.FRAME_HEIGHT)
    window_name = "RC Car Parking - Data Collector"

    print(f"Capturing from: {source}")
    print(f"Saving raw images to: {output_dir.resolve()}")
    print("Controls: [SPACE] Capture | [A] Toggle Auto-Capture | [Q] Quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to grab frame from camera.")
                break

            if frame.shape[1] != config.FRAME_WIDTH or frame.shape[0] != config.FRAME_HEIGHT:
                frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))

            now = time.monotonic()
            if auto_capture and (now - last_auto_save) >= config.AUTO_CAPTURE_INTERVAL:
                filepath = save_raw_frame(frame, output_dir)
                saved_count += 1
                last_auto_save = now
                flash_until = now + 0.15
                print(f"[AUTO] Saved {filepath.name} (total: {saved_count})")

            display = build_display_frame(frame, saved_count, auto_capture, flash_until)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                filepath = save_raw_frame(frame, output_dir)
                saved_count += 1
                flash_until = time.monotonic() + 0.15
                print(f"[MANUAL] Saved {filepath.name} (total: {saved_count})")
            elif key in (ord("a"), ord("A")):
                auto_capture = not auto_capture
                last_auto_save = 0.0
                state_str = "ON" if auto_capture else "OFF"
                print(f"Auto-Capture toggled {state_str}")
            elif key in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
