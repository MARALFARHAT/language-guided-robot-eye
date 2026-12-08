"""Ask three desk-object questions on a live webcam and record the observed answers."""

import argparse
import csv
from pathlib import Path

import cv2

from desk_examples import DeskExamples
from eye_logic import choose_target, match_detection
import robot_eye as app


REQUESTS = (
    ("Find something that I can write with", "live-writing-tool.jpg"),
    ("Find the pencil case", "live-find-case.jpg"),
    ("Where is the pencil case?", "live-case.jpg"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=12)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "live-requests.csv"
    if path.exists() or any((args.out / name).exists() for _, name in REQUESTS):
        parser.error("Choose a result directory without an existing stationery run.")

    model = app.load_detector(app.parse_args(["--stationery", "--no-llm", "--dry-run"]))
    examples = DeskExamples()
    vocabulary = set(model.names.values()) | {"writing tool", "pencil case"}
    camera, _ = app.open_camera(cv2, args.camera, wide=True)
    try:
        # Allow automatic exposure to settle before the first question.
        for _ in range(15):
            if not camera.read()[0]:
                raise RuntimeError("Camera stopped during warm-up.")
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("request", "frame", "selected", "location", "method", "score", "box_xyxy_px"))
            for request, still in REQUESTS:
                saved = False
                matched = 0
                for number in range(1, args.frames + 1):
                    ok, frame = camera.read()
                    if not ok:
                        raise RuntimeError("Camera stopped during the live run.")
                    detections = app.detect(model, frame, None) + examples.detect(frame)
                    selected, _ = choose_target(request, {item.label for item in detections},
                                                use_llm=False, vocabulary=vocabulary)
                    item = match_detection(selected, detections, None, vocabulary=vocabulary) if selected else None
                    location = app.image_location(item.box, frame.shape) if item else ""
                    writer.writerow((request, number, selected or "NONE", location,
                                     item.source if item else "", round(item.confidence, 4) if item else "",
                                     " ".join(str(round(v)) for v in item.box) if item else ""))
                    status = f"{selected} | {location} of camera view" if item else "No confirmed match"
                    app.draw(cv2, frame, [item] if item else [], item, ["Live C270 | stationery", request, status])
                    if item:
                        matched += 1
                        if not saved:
                            if not cv2.imwrite(str(args.out / still), frame):
                                raise OSError(f"Could not save {still}")
                            saved = True
                    cv2.imshow("Robot Eye - live stationery requests", cv2.resize(frame, (768, 432)))
                    if cv2.waitKey(1) & 255 in (27, ord("q")):
                        return
                stream.flush()
                print(f"{request}: {matched}/{args.frames} frames selected an object", flush=True)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
