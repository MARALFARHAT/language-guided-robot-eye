"""Continuously check a named object in the C270 view."""

from contextlib import ExitStack, closing
import csv
from datetime import datetime, timezone
from pathlib import Path
import time

import cv2

from desk_grounded import DeskGrounded
from desk_pan import DeskPan, PAN_STOPS
from desk_presence import PresenceTracker, parse_question
from desk_yolo import load_desk_yolo, predict_yolo
from eye_head import Head
import robot_eye as app


SHORTCUTS = {
    ord("1"): "Is there a pencil?",
    ord("2"): "Where is the pencil case?",
    ord("3"): "Where is the computer mouse?",
    ord("4"): "Is there a doll?",
    ord("5"): "Where is the pen?",
}
WINDOW = "Robot Eye - desk search"
LOG_FIELDS = ["utc", "request", "target", "answer", "location", "box_xyxy_px"]


class DeskSearch:
    def __init__(self):
        self.grounded = DeskGrounded()
        self.yolo = load_desk_yolo()
        self.ask(SHORTCUTS[ord("1")])

    def ask(self, request):
        self.request = request.strip()
        self.target = parse_question(self.request)
        self.tracker = PresenceTracker(self.target) if self.target else None

    def observe(self, frame):
        if self.tracker is None:
            return None
        yolo = predict_yolo(self.yolo, frame)
        grounded = self.grounded.detect(frame, self.target)
        return self.tracker.update(yolo, grounded)


def render(frame, request, answer, *, entry=None, motor=False, motion=""):
    scale = min(880 / frame.shape[1], 1)
    view = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    view = cv2.copyMakeBorder(view, 78, 61 if motor else 36, 0, 0,
                              cv2.BORDER_CONSTANT, value=(30, 27, 25))
    def line(text, y, color=(243, 245, 245), size=.62):
        cv2.putText(view, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
    if entry is None:
        line(request, 28)
        message = answer.message if answer else (
            "Checking the next view..." if motor and parse_question(request)
            else "Try a named desk object, such as a pencil or a mouse."
        )
        if answer and answer.match is not None:
            location = app.image_location(answer.match.box, frame.shape)
            message = f"{answer.message}  {location.capitalize()} of the camera view."
            x1, y1, x2, y2 = (round(v * scale) for v in answer.match.box)
            cv2.rectangle(view, (x1, 78+y1), (x2, 78+y2), (98, 221, 126), 3)
        line(message, 58, (158, 226, 166) if answer and answer.match else (136, 208, 246), .58)
    else:
        line("Ask about an object in the camera view", 28)
        line(entry[-72:] + "_", 58)
    controls = "Enter: ask    Esc: cancel" if entry is not None else "1 pencil    2 case    3 mouse    4 doll    5 pen    I ask    Q quit"
    if motor:
        line(motion, view.shape[0]-38, size=.55)
        if entry is None:
            controls += "    P pause/resume"
    line(controls, view.shape[0]-12, size=.51)
    return view


class MovingDesk:
    def __init__(self, head, search):
        self.head = head
        self.search = search
        self.paused = False
        self.restart()

    def restart(self):
        self.control = DeskPan(self.head.pan, time.monotonic())
        self.search.ask(self.search.request)

    def observe(self, frame):
        if not self.search.target or self.paused:
            return self.search.observe(frame), False
        action = self.control.tick(self.head.pan, time.monotonic())
        if action.pan is not None:
            self.head.angles(action.pan, 90)
            return None, False
        if action.reset:
            self.search.tracker = PresenceTracker(self.search.target)
        if self.control.phase == "finished":
            return self.search.observe(frame), False
        if not self.control.should_observe:
            return None, False
        answer = self.search.observe(frame)
        action = self.control.observe(self.head.pan, answer, frame.shape[1], time.monotonic())
        if action.pan is not None:
            self.head.angles(action.pan, 90)
        return answer, True

    def status(self, editing):
        if self.paused or editing or not self.search.target:
            state = "Holding position"
        else:
            descriptions = {
                "looking": "Looking for the object", "moving": "Turning to the next view",
                "settling": "Waiting for the camera to settle", "tracking": "Following the object",
                "centered": "Object centered horizontally", "finished": "Search stopped",
            }
            reasons = {
                "range_searched": "Checked the desk range", "pan_limit": "Reached the pan limit",
                "search_timeout": "Search time reached", "centering_timeout": "Centering time reached",
                "no_image_response": "Position did not improve", "target_lost_again": "Lost sight of the object",
                "last_confirmed_view": "Parked at the best previously confirmed view",
                "park_timeout": "Parking time reached",
            }
            state = reasons.get(self.control.reason, descriptions[self.control.phase])
            if self.control.returning_to_view and self.control.phase != "finished":
                state = "Returning to the best previously confirmed view"
        return f"{state}  |  Pan {self.head.pan} deg"


def log_path(requested):
    path = Path(requested)
    if path == app.ROOT / "trials_log.csv":
        path = path.with_name("desk_search_trials.csv")
    if path.is_file() and path.stat().st_size:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if next(csv.reader(stream), []) != LOG_FIELDS:
                raise ValueError(f"Use a new desk-search log. {path} has a different CSV header.")
    path.parent.mkdir(exist_ok=True, parents=True)
    return path


def run(args):
    path = log_path(args.log)
    search = DeskSearch()
    search.ask(args.intent or SHORTCUTS[ord("1")])
    if args.port and not search.target:
        raise ValueError("Choose a recognized tabletop object before starting powered search.")
    with ExitStack() as stack:
        recorder = None
        if args.record_search:
            from pan_recording import PanRecording
            recorder = PanRecording(args.record_search, target=search.target)
            stack.callback(recorder.close, "window_closed")
        camera, _ = app.open_camera(cv2, args.camera, wide=True)
        stack.callback(camera.release)
        head = moving = None
        if args.port:
            head = stack.enter_context(closing(Head(port=args.port, pan_limits=(PAN_STOPS[0],PAN_STOPS[-1]),
                                                   tilt_limits=(90,90))))
            head.light_off()
            head.center()
            # The serial handshake resets the Uno. Discard buffered images of its previous pose.
            for _ in range(18):
                if not camera.grab():
                    raise RuntimeError("Camera stopped during the initial centering movement.")
            moving = MovingDesk(head, search)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        stack.callback(cv2.destroyAllWindows)
        stream = stack.enter_context(path.open("a+", newline="", encoding="utf-8"))
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(LOG_FIELDS)
        entry = previous = None
        count = 0
        print(f"Desk search on camera {args.camera}. Press I to type a request.", flush=True)
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Camera stopped returning images.")
            before = head.pan if head else None
            answer, settled = None, False
            if entry is None:
                if moving:
                    answer, settled = moving.observe(frame)
                else:
                    answer = search.observe(frame)
            if answer is not None:
                match = answer.match
                location = app.image_location(match.box,frame.shape) if match else ""
                current = (search.request, answer.state, location)
                if current != previous:
                    box = " ".join(str(round(n)) for n in match.box) if match else ""
                    writer.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                     search.request, search.target, answer.state, location, box])
                    stream.flush()
                    print(f"{search.request} -> {answer.message} {location}", flush=True)
                    previous = current
            view = render(frame, search.request, answer, entry=entry, motor=bool(head),
                          motion=moving.status(entry is not None) if moving else "")
            cv2.imshow(WINDOW, view)
            if recorder and recorder.active:
                recorder.add(frame, view, before, head.pan, moving.control.phase, answer,
                             settled=settled, done=moving.control.reason or None)
            key = cv2.waitKey(10) & 255
            count += 1
            if (args.max_frames and count >= args.max_frames) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if entry is not None:
                if key in (10, 13):
                    if entry.strip():
                        search.ask(entry)
                    if moving:
                        moving.restart()
                    entry = previous = None
                elif key == 27:
                    entry = None
                    if moving:
                        moving.restart()
                elif key in (8,127):
                    entry = entry[:-1]
                elif 32 <= key <= 126 and len(entry) < 140:
                    entry += chr(key)
            elif key in (27, ord("q"), ord("Q")):
                break
            elif key in (ord("i"), ord("I")):
                entry = ""
                if recorder and recorder.active:
                    recorder.close("request_interrupted")
            elif moving and key in (ord("p"), ord("P")):
                moving.paused = not moving.paused
                moving.restart()
                if recorder and recorder.active:
                    recorder.close("paused")
            elif key in SHORTCUTS:
                if recorder and recorder.active:
                    recorder.close("new_request")
                search.ask(SHORTCUTS[key])
                if moving:
                    moving.restart()
                previous = None
