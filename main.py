import argparse
import sys

import cv2
import pandas as pd
from ultralytics import YOLO


EMPTY = "EMPTY"
APPROACH = "APPROACH"
OCCUPIED = "OCCUPIED"


#State machine

def next_state(current_state: str, person_in_roi: bool) -> str:
    """Return the next state given the current state and detection result"""
    if current_state == EMPTY:
        return APPROACH if person_in_roi else EMPTY
    if current_state == APPROACH:
        return OCCUPIED if person_in_roi else EMPTY
    if current_state == OCCUPIED:
        return EMPTY if not person_in_roi else OCCUPIED
    return EMPTY


def update_state(current_state: str, person_in_roi: bool, frame: int, fps: float) -> tuple[str, bool]:
    new_state = next_state(current_state, person_in_roi)
    changed = new_state != current_state
    if changed:
        seconds = frame / fps if fps > 0 else 0
        print(f"[frame {frame} | {seconds:.2f}s] {current_state} -> {new_state}")
    return new_state, changed


#utils

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Table occupancy detector")
    parser.add_argument("--video", required=True, help="Path to input video file")
    return parser.parse_args()


def load_model() -> YOLO:
    return YOLO("yolov8n.pt")


def detect_persons(model: YOLO, frame) -> list[tuple[int, int, int, int]]:
    """Returns list of (x1, y1, x2, y2) boxes for class person detections"""
    results = model(frame, verbose=False)[0]
    boxes = []
    for box in results.boxes:
        if int(box.cls[0]) == 0:  # class 0 = person
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            boxes.append((x1, y1, x2, y2))
    return boxes


def is_person_in_roi(person_box: tuple[int, int, int, int], roi: tuple[int, int, int, int]) -> bool:
    px1, py1, px2, py2 = person_box
    rx, ry, rw, rh = roi
    rx2, ry2 = rx + rw, ry + rh
    return px1 < rx2 and px2 > rx and py1 < ry2 and py2 > ry


def select_roi(cap: cv2.VideoCapture) -> tuple[int, int, int, int]:
    """Show the first frame and let the user drag an ROI rectangle.

    Returns:
        (x, y, w, h) of the selected region. Falls back to the full frame
        if the user confirms without drawing a selection.
    """
    ret, frame = cap.read()
    if not ret:
        print("Error: cannot read first frame for ROI selection")
        sys.exit(1)

    roi = cv2.selectROI("Select ROI", frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select ROI")

    x, y, w, h = roi
    if w == 0 or h == 0:
        print("No ROI selected, using full frame")
        h_full, w_full = frame.shape[:2]
        return 0, 0, w_full, h_full

    return x, y, w, h


def draw_frame(frame, roi: tuple[int, int, int, int], persons: list, state: str) -> None:
    """Draw the ROI rectangle and person bounding boxes onto the frame in-place.

    ROI is green when EMPTY, red otherwise. Person boxes are drawn in orange.
    """
    x, y, w, h = roi
    roi_color = (0, 255, 0) if state == EMPTY else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x + w, y + h), roi_color, 2)

    for px1, py1, px2, py2 in persons:
        cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 165, 0), 2)


#Analytics

def analyze_events(df: pd.DataFrame) -> None:
    approach_times = df[df["state"] == APPROACH]["timestamp"].tolist()

    if len(approach_times) < 2:
        print("\nAnalytics: not enough EMPTY->APPROACH transitions to compute delay.")
        return

    delays = [approach_times[i + 1] - approach_times[i] for i in range(len(approach_times) - 1)]
    avg_delay = sum(delays) / len(delays)

    print(f"\nAnalytics:")
    print(f"  EMPTY->APPROACH transitions: {len(approach_times)}")
    print(f"  Delays between transitions (s): {[f'{d:.2f}' for d in delays]}")
    print(f"  Average delay: {avg_delay:.2f}s")


#Main pipeline

def process_video(video_path: str) -> None:
    """Run the full detection pipeline on the given video file.

    Steps:
        1. Open the video and let the user select an ROI.
        2. Process every frame: detect persons, update state machine.
        3. Write annotated frames to output.mp4.
        4. Print an event log and analytics summary.
    """
    model = load_model()
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: cannot open video '{video_path}'")
        sys.exit(1)

    roi = select_roi(cap)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    x, y, w, h = roi
    print(f"ROI: x={x}, y={y}, w={w}, h={h}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        "output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_w, frame_h)
    )

    state = EMPTY
    frame_number = 0
    events = [{"timestamp": 0.0, "state": state}]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        persons = detect_persons(model, frame)
        person_in_roi = any(is_person_in_roi(box, roi) for box in persons)

        state, changed = update_state(state, person_in_roi, frame_number, fps)
        if changed:
            events.append({"timestamp": frame_number / fps, "state": state})

        draw_frame(frame, roi, persons, state)
        writer.write(frame)
        frame_number += 1

    cap.release()
    writer.release()
    print(f"Done. Processed {frame_number} frames. Final state: {state}")

    df = pd.DataFrame(events)
    print(df.to_string(index=False))
    analyze_events(df)


def main() -> None:
    args = parse_args()
    process_video(args.video)


if __name__ == "__main__":
    main()
