"""Save desk-search answers and camera evidence for one layout."""

import argparse
import csv
from pathlib import Path

import cv2

from desk_search import DeskSearch, render
from desk_presence import PresenceTracker, parse_question
from desk_yolo import predict_yolo
from robot_eye import open_camera, image_location


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", type=int)
    source.add_argument("--images", nargs="+", type=Path)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ask", nargs="+", required=True)
    args = parser.parse_args()
    targets = [parse_question(q) for q in args.ask]
    if not all(targets) or len(set(targets)) != len(targets) or args.frames < 1:
        parser.error("Use distinct supported objects and a positive frame count.")
    if args.images and len({p.resolve() for p in args.images}) != len(args.images):
        parser.error("Supply distinct camera frames.")
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out/"answers.csv"
    if csv_path.exists():
        parser.error("Choose a fresh result directory.")
    models = DeskSearch()
    trackers = [PresenceTracker(t) for t in targets]
    camera = None
    if args.camera is not None:
        camera, _ = open_camera(cv2, args.camera, wide=True)
    try:
        if camera is not None:
            for _ in range(15):
                if not camera.read()[0]:
                    raise OSError("No image from camera during warm-up.")
        with csv_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame", "request", "state", "answer", "location", "box_xyxy_px"])
            count = len(args.images) if args.images else args.frames
            for i in range(count):
                if camera is not None:
                    ok, image = camera.read()
                    if not ok:
                        raise OSError("Camera stopped during test.")
                    if not cv2.imwrite(str(args.out / f"camera-{i+1}.jpg"), image):
                        raise OSError("Could not save the camera image.")
                else:
                    image = cv2.imread(str(args.images[i]))
                    if image is None:
                        raise OSError(f"Cannot read {args.images[i]}")
                yolo = predict_yolo(models.yolo, image)
                for question, target, tracker in zip(args.ask, targets, trackers):
                    answer = tracker.update(yolo, models.grounded.detect(image, target))
                    match = answer.match
                    location = image_location(match.box, image.shape) if match else ""
                    box = " ".join(str(round(v)) for v in match.box) if match else ""
                    writer.writerow([i+1, question, answer.state, answer.message, location, box])
                    if i == count - 1:
                        view = render(image, question, answer)
                        if not cv2.imwrite(str(args.out / (target.replace(" ", "-")+".jpg")), view):
                            raise OSError("Could not save annotated result.")
                        print(f"{question} -> {answer.message} {location}", flush=True)
                stream.flush()
    finally:
        if camera is not None:
            camera.release()


if __name__ == "__main__":
    main()
