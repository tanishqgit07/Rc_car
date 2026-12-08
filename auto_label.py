"""Auto-label streamed or live webcam frames using an initial trained YOLO26 model."""

import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2
from ultralytics import YOLO

from collect_data import open_camera
import config
from main import extract_detections


def boxes_to_yolo_lines(
    boxes: list[list[float]],
    frame_width: int,
    frame_height: int,
    class_id: int = 0,
) -> list[str]:
    """Convert [x1, y1, x2, y2, conf] detections into normalized YOLO label lines."""
    lines: list[str] = []
    for x1, y1, x2, y2, _ in boxes:
        cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / frame_width))
        cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / frame_height))
        bw = max(0.0, min(1.0, (x2 - x1) / frame_width))
        bh = max(0.0, min(1.0, (y2 - y1) / frame_height))
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def save_labeled_sample(
    frame,
    boxes: list[list[float]],
    images_dir: Path,
    labels_dir: Path,
) -> Path:
    """Save an unannotated image and its matching YOLO .txt label file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    stem = f"frame_{timestamp}"
    img_path = images_dir / f"{stem}.jpg"
    lbl_path = labels_dir / f"{stem}.txt"

    h, w = frame.shape[:2]
    lines = boxes_to_yolo_lines(boxes, frame_width=w, frame_height=h, class_id=0)

    cv2.imwrite(str(img_path), frame)
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return img_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-label frames from CAMERA_SOURCE using a trained parking model."
    )
    parser.add_argument("--model", default=config.MODEL_PATH, help="Path to trained YOLO26 weights")
    parser.add_argument("--fps", type=float, default=2.0, help="Sampling rate in frames per second")
    parser.add_argument(
        "--save-empty",
        action="store_true",
        help="Also save frames with zero detections (creates empty .txt negative samples)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model '{model_path}' not found. Train a starter v1 model first "
            f"before running auto_label.py."
        )

    output_root = Path(config.AUTO_LABELED_DIR)
    images_dir = output_root / "images"
    labels_dir = output_root / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    cap = open_camera(config.CAMERA_SOURCE, config.FRAME_WIDTH, config.FRAME_HEIGHT)

    interval = 1.0 / max(args.fps, 0.1)
    last_saved = 0.0
    saved_count = len(list(images_dir.glob("*.jpg")))
    paused = False

    print(f"Auto-labeling to {output_root.resolve()} at {args.fps:.1f} FPS")
    print("Controls: [SPACE] Pause/Resume | [Q] Quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame from source.")
                break

            if frame.shape[1] != config.FRAME_WIDTH or frame.shape[0] != config.FRAME_HEIGHT:
                frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))

            results = model.predict(frame, conf=config.CONF_THRESHOLD, verbose=False)
            empty_spots, _ = extract_detections(results[0], model.names)

            now = time.monotonic()
            if not paused and (now - last_saved) >= interval:
                if empty_spots or args.save_empty:
                    save_labeled_sample(frame, empty_spots, images_dir, labels_dir)
                    saved_count += 1
                    last_saved = now

            preview = frame.copy()
            for x1, y1, x2, y2, conf in empty_spots:
                cv2.rectangle(preview, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 120), 2)
                cv2.putText(
                    preview,
                    f"{config.TARGET_CLASS_NAME} {conf:.2f}",
                    (int(x1), max(16, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 120),
                    1,
                    cv2.LINE_AA,
                )

            status = "PAUSED" if paused else f"AUTO {args.fps:.1f} FPS"
            cv2.rectangle(preview, (0, 0), (config.FRAME_WIDTH, 32), (20, 20, 20), -1)
            cv2.putText(
                preview,
                f"{status} | Saved: {saved_count} | [SPACE] Pause  [Q] Quit",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("YOLO26 Auto-Labeler", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                paused = not paused
            elif key in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
