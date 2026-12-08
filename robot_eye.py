"""Language-guided tabletop camera. Run with --dry-run for laptop-only operation."""

import argparse
import csv
from contextlib import chdir
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
import site
import sys
from textwrap import shorten
import time

from eye_head import Head
from eye_logic import Detection, TABLETOP_LABELS, choose_target, match_detection, servo_step


# Starting values for a loose, uncalibrated SG90 pair. Match limits in robot_eye.ino.
PAN_MIN, PAN_MAX = 30, 150
TILT_MIN, TILT_MAX = 60, 110
# On this mount, increasing pan shifts a stationary object's image to the right.
PAN_SIGN, TILT_SIGN = -1, -1
KP_PAN, KP_TILT = 0.035, 0.035
DEADBAND_PX = 18
MAX_STEP_DEG = 3
CONTROL_INTERVAL_S = 0.10
LOCK_DWELL_S = 0.45
MIN_LOCK_FRAMES = 3
CONF_MIN = 0.40
ROOT = Path(__file__).resolve().parent
WINDOW = "Robot Eye"
MODEL_DIR = ROOT / "models"
STATIONERY_LABELS = (
    "pencil case", "pen", "pencil", "marker", "eraser", "notebook", "ruler",
    "scissors", "stapler", "cup", "black pouch", "book", "cell phone", "wallet",
    "screwdriver", "highlighter",
)
PAN_OBJECTS = TABLETOP_LABELS | {
    "adhesive tape", "calculator", "camera", "coffee cup", "coffee mug", "drinking glass",
    "earphone", "eraser", "flashlight", "glue stick", "highlighter", "insulated cup", "key", "marker",
    "mug", "notebook", "paper cup", "pen", "pencil", "pencil case", "phone", "ruler",
    "scissors", "smartphone", "stapler", "teacup", "thermos bottle", "water bottle", "writing tool",
}


@dataclass
class Trial:
    intent: str
    visible: tuple
    target: str | None
    selector: str
    started: float
    utc: str
    start_pan: int
    start_tilt: int
    previous_box: tuple | None = None
    frames: int = 0
    matched_frames: int = 0
    losses: int = 0
    missing: bool = False
    centered_since: float | None = None
    centered_frames: int = 0
    lock_s: float | None = None
    distance_mm: int | None = None
    next_control: float = 0.0
    pause_until: float = 0.0
    vocabulary: frozenset[str] = TABLETOP_LABELS
    view_only: bool = False

    def update(self, detections, shape, now, head, *, pan_only=False):
        if self.target is None or now < self.pause_until:
            return None
        self.frames += 1
        match = match_detection(self.target, detections, self.previous_box, vocabulary=self.vocabulary)
        if match is None:
            if self.previous_box is not None and not self.missing:
                self.losses += 1
            self.missing = True
            self.centered_since = None
            self.centered_frames = 0
            return None

        self.missing = False
        self.matched_frames += 1
        self.previous_box = match.box
        if self.view_only:
            return match
        x1, y1, x2, y2 = match.box
        height, width = shape[:2]
        error_x = (x1 + x2 - width) / 2
        error_y = (y1 + y2 - height) / 2
        if abs(error_x) <= DEADBAND_PX and abs(error_y) <= DEADBAND_PX:
            self.centered_frames += 1
            if self.centered_since is None:
                self.centered_since = now
            if (self.lock_s is None and self.centered_frames >= MIN_LOCK_FRAMES
                    and now - self.centered_since >= LOCK_DWELL_S):
                self.lock_s = now - self.started
                if not pan_only:
                    self.distance_mm = head.distance_mm()
                    head.gesture("N")
                    self.pause_until = now + 1.0
            return match

        self.centered_since = None
        self.centered_frames = 0
        if now >= self.next_control:
            pan = head.pan + servo_step(error_x, KP_PAN, PAN_SIGN, DEADBAND_PX, MAX_STEP_DEG)
            pan = min(PAN_MAX, max(PAN_MIN, pan))
            tilt = head.tilt
            if not pan_only:
                tilt += servo_step(error_y, KP_TILT, TILT_SIGN, DEADBAND_PX, MAX_STEP_DEG)
                tilt = min(TILT_MAX, max(TILT_MIN, tilt))
            if (pan, tilt) != (head.pan, head.tilt):
                head.angles(pan, tilt)
            self.next_control = now + CONTROL_INTERVAL_S
        return match


def start_trial(intent, detections, use_llm, head, vocabulary=TABLETOP_LABELS):
    visible = tuple(sorted({item.label for item in detections if item.label in vocabulary}))
    started = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    choice, mode = choose_target(intent, visible, use_llm=use_llm, vocabulary=vocabulary)
    view_only = bool(choice and not head.is_dry_run and choice.casefold() not in PAN_OBJECTS)
    return Trial(intent, visible, choice, mode, started, utc, head.pan, head.tilt,
                 vocabulary=vocabulary, view_only=view_only)


def write_trial(path, trial, dry_run, end_reason):
    row = {
        "started_utc": trial.utc,
        "dry_run": int(dry_run),
        "intent": trial.intent,
        "seen": "|".join(trial.visible),
        "choice": trial.target or "",
        "selector": trial.selector,
        "start_pan_deg": trial.start_pan,
        "start_tilt_deg": trial.start_tilt,
        "locked": int(trial.lock_s is not None),
        "seconds_to_lock": "" if trial.lock_s is None else round(trial.lock_s, 3),
        "distance_mm": "" if trial.distance_mm is None else trial.distance_mm,
        "tracking_frames": trial.frames,
        "matched_frames": trial.matched_frames,
        "loss_events": trial.losses,
        "end_reason": end_reason,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8", newline="") as stream:
        stream.seek(0, 2)
        empty = stream.tell() == 0
        writer = csv.DictWriter(stream, fieldnames=row)
        if empty:
            writer.writeheader()
        writer.writerow(row)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Simulate the head without opening a serial port.")
    mode.add_argument("--port", help="Arduino serial port, e.g. COM5.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default 0).")
    parser.add_argument("--no-llm", action="store_true", help="Use local keyword selection.")
    parser.add_argument("--pan-only", action="store_true", help="Track with pan only. Fix the camera height manually.")
    parser.add_argument("--detector", choices=("tabletop", "yoloe"), help="Use the original tabletop detector or YOLOE scene recognition.")
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--look-for", nargs="+", metavar="LABEL", help='Give YOLOE your own visual labels, e.g. --look-for "glue stick" "binder clip".')
    prompts.add_argument("--stationery", "--desk-search", action="store_true", help="Check a named desk object across successive camera frames.")
    parser.add_argument("--intent", help="Submit this intent on the first frame. Otherwise press i in the window.")
    parser.add_argument("--log", type=Path, default=ROOT / "trials_log.csv", help="Trial CSV path.")
    parser.add_argument("--max-frames", type=int, help="Quit after this many frames (for a bounded smoke test).")
    parser.add_argument("--record-search", type=Path, metavar="DIRECTORY",
                        help="Save the first powered desk search, camera video and pan measurements.")
    args = parser.parse_args(argv)
    if args.record_search and not (args.stationery and args.port):
        parser.error("--record-search requires --desk-search and --port")
    if args.stationery:
        args.look_for = list(STATIONERY_LABELS)
    if args.look_for:
        if args.detector == "tabletop":
            parser.error("--look-for and --stationery require the yoloe detector")
        args.look_for = list(dict.fromkeys(" ".join(label.lower().split()) for label in args.look_for))
        if "" in args.look_for:
            parser.error("Each --look-for label must contain text.")
    if args.detector is None:
        args.detector = "yoloe" if args.look_for else "tabletop"
    if args.camera < 0 or (args.max_frames is not None and args.max_frames < 1):
        parser.error("--camera must be nonnegative and --max-frames must be positive")
    return args


def open_camera(cv2, index, *, wide=False, full=False):
    """Prefer full-height 4:3 MJPEG when requested, with the usual 720p fallback."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
    heights = (720,) if wide else (None,)
    if full:
        heights = (960, 720)
    for backend in backends:
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            for height in heights:
                if height is not None:
                    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                for _ in range(3):
                    ok, frame = camera.read()
                    if ok and frame is not None and frame.size:
                        # Some drivers silently substitute a smaller frame.
                        if height == 960 and frame.shape[:2] != (960, 1280):
                            continue
                        return camera, frame
        camera.release()
    raise RuntimeError(f"Camera {index} returned no frames. Close other camera apps or try another --camera index.")


def load_detector(args):
    from ultralytics import YOLO, YOLOE

    if args.detector == "tabletop":
        return YOLO(str(ROOT / "yolov8n.pt"))
    if not args.look_for:
        checkpoint = MODEL_DIR / "yoloe-11s-seg-pf.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing YOLOE scene weights: {checkpoint}. See README.md for the model link.")
        return YOLOE(str(checkpoint))

    assets = MODEL_DIR / "text"
    weights = assets / "yoloe-11s-seg.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing text-prompt asset: {weights}. See README.md for the model links.")
    model = YOLOE(str(weights))
    cached = assets / "stationery-embeddings.npz"
    if args.stationery and cached.is_file():
        import numpy as np
        import torch

        with np.load(cached, allow_pickle=False) as data:
            labels = data["labels"].tolist()
            embeddings = data["embeddings"]
        if labels != args.look_for or embeddings.shape != (1, len(labels), 512):
            raise ValueError(f"The stationery embedding file does not match the preset: {cached}")
        model.set_classes(labels, torch.from_numpy(embeddings))
        return model
    if not (assets / "mobileclip_blt.ts").is_file():
        raise FileNotFoundError(f"Missing text encoder: {assets / 'mobileclip_blt.ts'}. See README.md for the model links.")
    if (assets / "tokenizer").is_dir():
        site.addsitedir(str(assets / "tokenizer"))
    if find_spec("clip") is None:
        raise RuntimeError("The CLIP tokenizer is required for --look-for. See README.md for installation.")
    # Ultralytics resolves its text encoder from the working directory during setup.
    with chdir(assets):
        model.set_classes(args.look_for)
    return model


def detect(model, frame, class_ids):
    confidence = 0.25 if class_ids is None else CONF_MIN
    result = model.predict(frame, classes=class_ids, conf=confidence, verbose=False)[0]
    detections = []
    for box, confidence, category in zip(result.boxes.xyxy.tolist(),
                                         result.boxes.conf.tolist(), result.boxes.cls.tolist()):
        detections.append(Detection(result.names[int(category)], confidence, tuple(box)))
    return detections


def image_location(box, shape):
    """Describe the box center in a three-by-three grid of the current frame."""
    x1, y1, x2, y2 = box
    height, width = shape[:2]
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    column = max(0, min(2, int(3 * center_x / width)))
    row = max(0, min(2, int(3 * center_y / height)))
    return (
        ("upper left", "upper middle", "upper right"),
        ("middle left", "center", "middle right"),
        ("lower left", "lower middle", "lower right"),
    )[row][column]


def draw(cv2, frame, detections, match, lines):
    for item in detections:
        selected = item == match
        color = (70, 225, 70) if selected else (235, 180, 70)
        x1, y1, x2, y2 = (int(v) for v in item.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if selected else 1)
        caption = (f"{item.label} [bench example]" if item.source == "bench example"
                   else f"{item.label} {item.confidence:.0%}")
        cv2.putText(frame, caption, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
    height, width = frame.shape[:2]
    cx, cy = width // 2, height // 2
    cv2.drawMarker(frame, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 18, 1)
    for i, line in enumerate(lines):
        pos = (8, 21 + 22 * i)
        cv2.putText(frame, line, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)


def camera_loop(cv2, camera, frame, model, args, head, desk_examples=None):
    all_names = args.detector == "yoloe"
    vocabulary = frozenset(model.names.values()) if all_names else TABLETOP_LABELS
    if desk_examples is not None:
        vocabulary |= {"pencil case", "writing tool"}
    class_ids = None if all_names else [i for i, label in model.names.items() if label in vocabulary]
    if class_ids == []:
        raise RuntimeError("The loaded model has no supported tabletop classes.")
    trial = None
    pending = args.intent
    case_clue_allowed = False
    entry = None
    status = "Place a cup in view, then press i to enter an intent."
    mode = "DRY RUN" if head.is_dry_run else args.port
    if all_names:
        mode += " | YOLOE"
        status = "Press i and ask for an object you see."
    if args.pan_only:
        mode += " | PAN ONLY"
    frame_count = 0
    end_reason = "quit"
    try:
        while True:
            detections = detect(model, frame, class_ids)
            if desk_examples is not None:
                detections.extend(desk_examples.detect(frame))
                # Recognize small objects at native resolution. Keep servo gains in 640-wide pixels.
                if frame.shape[1] > 640:
                    scale = 640 / frame.shape[1]
                    height = round(frame.shape[0] * scale)
                    detections = [replace(d, box=tuple(v * scale for v in d.box)) for d in detections]
                    frame = cv2.resize(frame, (640, height), interpolation=cv2.INTER_AREA)
            frame_count += 1
            if all_names and pending and pending.casefold().strip(" ?!.") in (
                "what do you see", "what can you see", "list objects", "what is on the table",
                "what's on the table", "what objects do you see",
            ):
                labels = sorted({item.label for item in detections})
                inventory = "Visible: " + ", ".join(labels) if labels else "No objects detected in this frame."
                print(inventory, flush=True)
                status = shorten(inventory, width=58, placeholder="...")
                pending = None
            if pending:
                explicit_case = (args.stationery and
                                 choose_target(pending, ["pencil case"], use_llm=False, vocabulary=vocabulary)[0] == "pencil case")
                # A pencil-case request needs an identified case. A generic pouch is only a visual clue.
                trial = start_trial(pending, detections, not args.no_llm and not explicit_case, head, vocabulary)
                case_clue_allowed = explicit_case and trial.target is None
                pending = None
                if trial.target is None:
                    status = f"No matching object ({trial.selector}). Press i to try again."
                    write_trial(args.log, trial, head.is_dry_run, "no_match")
                    trial = None
                    if not args.pan_only and not all_names:
                        head.gesture("S")
                else:
                    status = f"Selected: {trial.target} ({trial.selector})"
                print(status, flush=True)
            match = None
            if trial is not None:
                now = time.monotonic()
                match = trial.update(detections, frame.shape, now, head, pan_only=args.pan_only)
                at_lock = (trial.centered_since is not None and trial.centered_frames >= MIN_LOCK_FRAMES
                           and now - trial.centered_since >= LOCK_DWELL_S)
                if trial.lock_s is not None and (now < trial.pause_until or at_lock):
                    distance = "" if trial.distance_mm is None else f" | {trial.distance_mm / 10:.1f} cm"
                    status = f"Locked: {trial.target} | first lock {trial.lock_s:.2f}s{distance}"
                elif match is None:
                    status = f"Selected: {trial.target} | waiting for the same object"
                elif trial.view_only:
                    status = f"Identified: {trial.target} ({trial.selector}) | on screen"
                else:
                    status = f"Selected: {trial.target} ({trial.selector}) | tracking"
            prompt = "i: new intent    c: center    q: quit"
            if all_names:
                prompt += "    v: list objects"
            if entry is not None:
                prompt = f"Intent: {entry[-55:]}_"
            heading = ("Desk finder | camera only" if args.stationery and head.is_dry_run
                       else f"{mode}    Pan {head.pan}   Tilt {head.tilt}")
            lines = [heading, status, prompt]
            if all_names and match is not None:
                lines.append(f"{trial.target}: {image_location(match.box, frame.shape)} of camera view")
            elif case_clue_allowed and not any(item.label == "pencil case" for item in detections):
                pouch = max((item for item in detections if item.label == "black pouch"),
                            key=lambda item: item.confidence, default=None)
                if pouch is not None:
                    lines.append(f"Possible case: black pouch, {image_location(pouch.box, frame.shape)} (unconfirmed)")
            draw(cv2, frame, detections, match, lines)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(10) & 0xff
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if entry is not None:
                if key in (10, 13):
                    pending = entry.strip()
                    entry = None
                    status = "Waiting for an intent." if not pending else "Selecting..."
                elif key == 27:
                    entry = None
                    status = "Intent entry canceled."
                elif key in (8, 127):
                    entry = entry[:-1]
                elif 32 <= key <= 126 and len(entry) < 200:
                    entry += chr(key)
            elif key in (ord("q"), 27):
                break
            elif all_names and key == ord("v"):
                case_clue_allowed = False
                if trial is not None:
                    write_trial(args.log, trial, head.is_dry_run, "new_intent")
                trial = None
                pending = "list objects"
            elif key in (ord("i"), ord("c")):
                case_clue_allowed = False
                if trial is not None:
                    write_trial(args.log, trial, head.is_dry_run, "new_intent" if key == ord("i") else "center")
                    trial = None
                if key == ord("i"):
                    entry = ""
                    status = "Type an intent, then press Enter. Esc cancels."
                else:
                    head.center()
                    status = "Centered."
            if args.max_frames and frame_count >= args.max_frames:
                end_reason = "frame_limit"
                break
            ok, frame = camera.read()
            if not ok or frame is None or not frame.size:
                raise RuntimeError(f"Camera {args.camera} stopped returning frames.")
    except (Exception, KeyboardInterrupt):
        end_reason = "interrupted"
        raise
    finally:
        if trial is not None:
            write_trial(args.log, trial, head.is_dry_run, end_reason)
    return frame_count


def main(argv=None):
    args = parse_args(argv)
    import cv2
    if args.stationery:
        from desk_search import run
        return run(args)
    model = load_detector(args)
    camera, first_frame = open_camera(cv2, args.camera)
    try:
        head = Head(port=args.port, pan_limits=(PAN_MIN, PAN_MAX), tilt_limits=(TILT_MIN, TILT_MAX))
        try:
            head.center()
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            print(f"Camera {args.camera} opened ({first_frame.shape[1]}x{first_frame.shape[0]}). "
                  "Focus the Robot Eye window for keyboard input.", flush=True)
            frames = camera_loop(cv2, camera, first_frame, model, args, head)
            print(f"Closed after {frames} frames.", flush=True)
        finally:
            head.close()
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")
    except Exception as error:
        print(f"Robot Eye: {error}", file=sys.stderr)
        sys.exit(1)
