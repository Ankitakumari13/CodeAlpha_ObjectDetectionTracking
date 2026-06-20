"""
CodeAlpha Internship - Artificial Intelligence Task 4
Object Detection and Tracking

Uses a pre-trained YOLOv8 model (via the `ultralytics` library) to detect
objects in a live webcam feed, then tracks each detected object across
frames (assigning a persistent tracking ID) using YOLO's built-in
ByteTrack tracker. Draws bounding boxes, class labels, confidence scores,
and tracking IDs on the live video feed.

Author: <Your Name>
"""

import argparse
import time

import cv2
from ultralytics import YOLO


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
MODEL_NAME = "yolov8n.pt"      # nano model: fastest, good for real-time webcam use
CONFIDENCE_THRESHOLD = 0.4      # minimum confidence to draw a detection
WINDOW_TITLE = "CodeAlpha - Object Detection & Tracking (press 'q' to quit)"


def generate_color(track_id: int):
    """Generate a consistent BGR color for a given tracking ID, so the
    same tracked object keeps the same box color across frames."""
    # Simple deterministic hash -> color mapping
    r = (track_id * 37) % 255
    g = (track_id * 91) % 255
    b = (track_id * 151) % 255
    return (int(b), int(g), int(r))


def draw_detections(frame, results):
    """Draws bounding boxes, class names, confidence, and tracking IDs
    on the given frame based on YOLO detection+tracking results."""
    if results.boxes is None or len(results.boxes) == 0:
        return frame, 0

    boxes = results.boxes
    class_names = results.names
    count = 0

    for box in boxes:
        confidence = float(box.conf[0])
        if confidence < CONFIDENCE_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_id = int(box.cls[0])
        class_label = class_names[class_id]

        # Tracking ID is only available when tracking is enabled and the
        # tracker has successfully assigned an ID to this detection.
        track_id = int(box.id[0]) if box.id is not None else None

        color = generate_color(track_id) if track_id is not None else (0, 255, 0)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Build label text
        if track_id is not None:
            label = f"ID {track_id} | {class_label} {confidence:.2f}"
        else:
            label = f"{class_label} {confidence:.2f}"

        # Draw label background + text
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w + 4, y1), color, -1)
        cv2.putText(
            frame, label, (x1 + 2, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA,
        )
        count += 1

    return frame, count


def run(source=0, model_path=MODEL_NAME, use_tracking=True):
    """Main loop: opens the video source, runs YOLO detection (+ tracking)
    frame by frame, overlays results, and displays the live feed."""
    print(f"Loading YOLO model: {model_path} ...")
    model = YOLO(model_path)
    print("Model loaded. Opening video source...")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Could not open video source '{source}'. "
              f"If using a webcam, check that it's connected and not in use by another app.")
        return

    prev_time = time.time()
    fps_display = 0.0

    print("Press 'q' in the video window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video stream or cannot read frame.")
            break

        # Run detection (with tracking if enabled). persist=True keeps
        # track IDs consistent across frames in the same video stream.
        if use_tracking:
            results = model.track(frame, persist=True, verbose=False)[0]
        else:
            results = model.predict(frame, verbose=False)[0]

        frame, object_count = draw_detections(frame, results)

        # Calculate and display FPS
        current_time = time.time()
        elapsed = current_time - prev_time
        prev_time = current_time
        if elapsed > 0:
            fps_display = 1.0 / elapsed

        cv2.putText(
            frame, f"FPS: {fps_display:.1f}  |  Objects: {object_count}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA,
        )

        cv2.imshow(WINDOW_TITLE, frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Video stream closed.")


def main():
    parser = argparse.ArgumentParser(description="Real-time Object Detection and Tracking")
    parser.add_argument(
        "--source", type=str, default="0",
        help="Video source: webcam index (e.g. 0) or path to a video file. Default: 0 (default webcam)",
    )
    parser.add_argument(
        "--model", type=str, default=MODEL_NAME,
        help=f"YOLO model to use (default: {MODEL_NAME}). Will auto-download on first run.",
    )
    parser.add_argument(
        "--no-track", action="store_true",
        help="Disable tracking IDs and only run plain detection.",
    )
    args = parser.parse_args()

    # Allow source to be an integer (webcam index) or a string (file path)
    source = int(args.source) if args.source.isdigit() else args.source

    run(source=source, model_path=args.model, use_tracking=not args.no_track)


if __name__ == "__main__":
    main()
