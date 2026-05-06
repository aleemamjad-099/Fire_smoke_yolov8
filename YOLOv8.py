"""
Fire & Smoke Detection — Offline Tester
========================================
Test the trained model on a single image OR a video file.
Run:
    python YOLOv8.py --mode image --source test_pics/fire.jpg
    python YOLOv8.py --mode video --source test_videos/smoke.mp4
"""

import argparse
import os
import sys
import logging

import cv2
from ultralytics import YOLO

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
CONFIG = {
    "model_path":       "optimized150.pt",
    "inference_size":   640,
    "base_conf":        0.4,            # YOLO pre-filter confidence
    "fire_confidence":  0.55,           # per-class threshold
    "smoke_confidence": 0.75,
    "video_delay_ms":   1,              # ms between frames (increase to slow down)
    "output_dir":       "runs/test",    # where saved results go
    "window_name":      "YOLOv8 Tester  |  Press Q to quit",
}
CLASS_MAP = {0: "fire", 1: "smoke"}
# ─────────────────────────────────────────────


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


def filter_boxes(boxes, fire_conf: float, smoke_conf: float):
    """Return only boxes that pass per-class confidence thresholds."""
    kept = []
    for box in boxes:
        cls_idx    = int(box.cls[0])
        confidence = float(box.conf[0])
        label      = CLASS_MAP.get(cls_idx)
        if label == "fire"  and confidence >= fire_conf:
            kept.append(box)
        elif label == "smoke" and confidence >= smoke_conf:
            kept.append(box)
    return kept


def run_image(model: YOLO, source: str):
    """Detect on a single image and display / save the result."""
    if not os.path.exists(source):
        log.error(f"Image not found: {source}")
        sys.exit(1)

    log.info(f"Running inference on image: {source}")
    frame   = cv2.imread(source)
    results = model.predict(source=frame, imgsz=CONFIG["inference_size"],
                             conf=CONFIG["base_conf"], show=False, verbose=False)

    kept = filter_boxes(results[0].boxes,
                        CONFIG["fire_confidence"], CONFIG["smoke_confidence"])
    results[0].boxes = results[0].boxes[kept] if kept else results[0].boxes[:0]
    annotated = results[0].plot()

    # Summary
    labels_found = set()
    for box in kept:
        lbl = CLASS_MAP.get(int(box.cls[0]), "unknown")
        labels_found.add(lbl)
    if labels_found:
        log.info(f"Detected: {', '.join(sorted(labels_found))}")
    else:
        log.info("Nothing detected above confidence thresholds.")

    # Save output
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    basename = os.path.splitext(os.path.basename(source))[0]
    out_path = os.path.join(CONFIG["output_dir"], f"{basename}_result.jpg")
    cv2.imwrite(out_path, annotated)
    log.info(f"Result saved → {out_path}")

    # Show
    cv2.imshow(CONFIG["window_name"], annotated)
    log.info("Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video(model: YOLO, source: str):
    """Detect on every frame of a video file and show live results."""
    if not os.path.exists(source):
        log.error(f"Video not found: {source}")
        sys.exit(1)

    log.info(f"Running inference on video: {source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        log.error("Could not open video file.")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_num    = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_num += 1
        results = model.predict(source=frame, imgsz=CONFIG["inference_size"],
                                conf=CONFIG["base_conf"], show=False, verbose=False)

        kept = filter_boxes(results[0].boxes,
                            CONFIG["fire_confidence"], CONFIG["smoke_confidence"])
        results[0].boxes = results[0].boxes[kept] if kept else results[0].boxes[:0]
        annotated = results[0].plot()

        # Frame counter overlay
        cv2.putText(annotated, f"Frame {frame_num}/{total_frames}",
                    (10, annotated.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        cv2.imshow(CONFIG["window_name"], annotated)
        if cv2.waitKey(CONFIG["video_delay_ms"]) & 0xFF in (ord("q"), ord("Q"), ord("d")):
            log.info("User requested exit.")
            break

    cap.release()
    cv2.destroyAllWindows()
    log.info("Video processing complete.")


def main():
    parser = argparse.ArgumentParser(
        description="Fire & Smoke Detection — Offline Tester",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode", choices=["image", "video"], required=True,
        help="Test on a static image or a video file",
    )
    parser.add_argument(
        "--source", required=True,
        help="Path to the image or video file",
    )
    parser.add_argument(
        "--model", default=CONFIG["model_path"],
        help=f"Path to YOLO model weights  (default: {CONFIG['model_path']})",
    )
    args = parser.parse_args()

    log.info(f"Loading model: {args.model}")
    model = YOLO(args.model)

    if args.mode == "image":
        run_image(model, args.source)
    else:
        run_video(model, args.source)


if __name__ == "__main__":
    main()