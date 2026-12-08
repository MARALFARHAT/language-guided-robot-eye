"""Replay controlled pen motions using the recorded C270 image and local detector."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from eye_logic import intersection_over_union
from operator_tracker import ObjectTracker
from operator_vision import OpenVision


ROOT = Path(__file__).resolve().parent
BENCH_FRAME = ROOT / "docs/demo/operator-console/view-138.jpg"
# Outline of the blue ballpoint in the original 1280 × 720 C270 exposure.
OUTLINE = np.array(
    [
        (327, 644),
        (368, 638),
        (383, 625),
        (419, 620),
        (451, 625),
        (461, 630),
        (753, 618),
        (762, 615),
        (913, 610),
        (924, 622),
        (968, 622),
        (1005, 632),
        (1003, 646),
        (980, 653),
        (924, 656),
        (919, 670),
        (769, 675),
        (760, 660),
        (460, 668),
        (450, 677),
        (408, 684),
        (383, 677),
        (370, 665),
        (328, 665),
    ],
    dtype=np.int32,
)


def frames(source, return_pose=(5, -118, -112)):
    mask = np.zeros(source.shape[:2], np.uint8)
    cv2.fillPoly(mask, [OUTLINE], 255)
    background = cv2.inpaint(source, cv2.dilate(mask, np.ones((9, 9), np.uint8)), 9, cv2.INPAINT_TELEA)
    # Each action is a rotation in degrees, a translation in pixels and a visibility.
    moves = [(0, 0, 0, "whole")]
    moves.extend((i, -6 * i, -9 * i, "whole") for i in range(1, 7))
    moves.extend(
        [
            (7, -42, -63, "partial"),
            (7, -47, -69, "partial"),
            (7, -47, -69, "hidden"),
            (7, -47, -69, "hidden"),
            (*return_pose, "returned"),
        ]
    )
    for index, (angle, dx, dy, visibility) in enumerate(moves):
        warp = cv2.getRotationMatrix2D((665.0, 648.0), angle, 1.0)
        warp[:, 2] += (dx, dy)
        poly = np.rint(cv2.transform(OUTLINE[None].astype(np.float32), warp)[0]).astype(np.int32)
        x, y, w, h = cv2.boundingRect(poly)
        truth = (x, y, x + w, y + h)
        if index == 0:
            yield source, truth, visibility
            continue
        image = background.copy()
        if visibility != "hidden":
            size = (image.shape[1], image.shape[0])
            warped = cv2.warpAffine(source, warp, size)
            blend = cv2.warpAffine(mask, warp, size)
            if visibility == "partial":
                # Cover the middle fifth of the pen with the background.
                blend[:, x + 2 * w // 5 : x + 3 * w // 5] = 0
            cv2.copyTo(warped, blend, image)
        yield image, truth, visibility


def run(source_path, output):
    source = cv2.imread(str(source_path))
    if source is None or source.shape[:2] != (720, 1280):
        raise ValueError("Use the original 1280 × 720 view-138.jpg.")
    engine = OpenVision()
    tracker = ObjectTracker()
    tracker.set_detector_interval(2.0)
    rows = []
    initial = None
    for index, (frame, truth, visibility) in enumerate(frames(source)):
        stamp = index / 7.0
        if index == 0 or visibility == "returned":
            detections = engine.detect(frame, "pen")
            visible = tracker.update(frame, detections, stamp)
            if index == 0:
                target = max(visible, key=lambda view: view.confidence, default=None)
                if target and intersection_over_union(target.box, truth) >= 0.6:
                    tracker.lock(target.id)
                    initial = target.id
        else:
            visible = tracker.follow_frame(frame, stamp)
        selected = next((view for view in visible if view.id == initial), None)
        rows.append(
            {
                "frame": index,
                "stamp_s": round(stamp, 3),
                "visibility": visibility,
                "visible_id": selected.id if selected else None,
                "observation": selected.source if selected else None,
                "box": [round(float(a), 1) for a in selected.box] if selected else None,
                "iou": round(intersection_over_union(selected.box, truth), 3) if selected else None,
            }
        )

    report = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_image": source_path.name,
        "scope": (
            "Controlled image replay of the photographed pen. Subsequent frames translate and rotate "
            "its pixels over an inpainted background, cover the middle fifth, completely hide it, "
            "then restore it at a new position. Grounding DINO runs on the initial and final images. "
            "The intermediate frames use optical flow only. This replay contains no physical hand movement."
        ),
        "backend": engine.backend,
        "command": "python verify_pen_motion.py --out pen-motion.json",
        "initial_id": initial,
        "visible_before_full_cover": sum(r["visible_id"] is not None for r in rows[:9]),
        "hidden_frames_without_box": sum(
            r["visible_id"] is None for r in rows if r["visibility"] == "hidden"
        ),
        "reacquired_initial_id": initial is not None and rows[-1]["visible_id"] == initial,
        "frames": rows,
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BENCH_FRAME)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.source, args.out)
    print(json.dumps({k: v for k, v in report.items() if k != "frames"}))
