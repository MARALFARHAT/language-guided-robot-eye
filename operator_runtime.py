"""Capture, local inference and tracking run independently of both Qt windows."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic, time

import cv2

from desk_pan import DeskPan, PAN_STOPS, SETTLE_TIME, pan_target
from eye_head import Head
from eye_logic import Detection, TABLETOP_LABELS, intersection_over_union
from operator_framing import centered_in_view, follow_crop
from operator_held import KNOWN_CROP_LABELS, HeldObjectRecognizer, HeldResult
from operator_queries import location, location_answer, normalize_query, pickup_context
from operator_scene import DESK, TOOLS, WIDE_DESK, WIDE_OBJECTS, is_tool
from operator_tracker import ObjectTracker, reproject_detections
from operator_vision import OpenVision, grip_searchable
from robot_eye import open_camera


@dataclass
class Frame:
    seq: int
    stamp: float
    image: object


@dataclass(frozen=True)
class Request:
    revision: int
    phrase: str
    crop: int | None
    ready: bool
    recovery: bool = False
    scene_ready: bool = False
    identify: bool = False
    prefer_grip: bool = False


class CameraBuffer:
    def __init__(self):
        self.lock = Lock()
        self.frame = None
        self.history = deque(maxlen=16)
        self.timestamps = deque(maxlen=45)

    def put(self, image, stamp):
        with self.lock:
            self.frame = Frame(1 if self.frame is None else self.frame.seq + 1, stamp, image)
            self.timestamps.append(stamp)
            if not self.history or stamp - self.history[-1].stamp >= 0.125:
                self.history.append(self.frame)

    def read(self):
        with self.lock:
            times = self.timestamps
            fps = (
                (len(times) - 1) / (times[-1] - times[0])
                if len(times) > 1 and times[-1] > times[0]
                else None
            )
            return self.frame, fps

    def between(self, start, end):
        with self.lock:
            images = [f.image for f in self.history if start < f.seq < end]
        if len(images) <= 3:
            return images
        return [images[0], images[len(images) // 2], images[-1]]


DIRECTIONS = (
    "PAN LEFT / TILT UP",
    "PAN RIGHT / TILT UP",
    "PAN RIGHT / TILT DOWN",
    "PAN LEFT / TILT DOWN",
    "CENTER",
)

# A hand often hides the pen for just a moment. Give the detector the entire
# stationary view before starting a crop search or changing the camera angle.
PICKUP_RECOVERY_SECONDS = 3.0
FIND_TIMEOUT = 90.0
CENTER_DWELL = .45
DESK_PAN_TARGETS = TABLETOP_LABELS | set(DESK.values()) | set(WIDE_DESK.values()) | set(WIDE_OBJECTS.values()) | set(TOOLS) | {
    "tools", "phone charger", "charger", "earbuds", "glasses", "eyeglasses", "keys",
    "mug", "pen", "pencil", "highlighter", "marker", "pouch", "case", "tape", "ruler",
}


def desk_motor_query(phrase):
    # Descriptive requests such as "white wireless mouse" keep their qualifiers
    # in the detector. Only named desk objects use the motor feedback loop.
    return any(phrase == name or phrase.endswith(" " + name) for name in DESK_PAN_TARGETS)


def cut_off(box, shape):
    height, width = shape[:2]
    x1, y1, x2, y2 = box
    return min(x1 / width, y1 / height, (width - x2) / width, (height - y2) / height) <= 0.012


def matches_query(label, phrase):
    return label == phrase or (phrase in ("tool", "tools") and is_tool(label))


def displayed_position(box, crop):
    left, top, right, bottom = crop
    x, y = (box[0] + box[2] - left - right) / (2 * (right-left)), (box[1] + box[3] - top - bottom) / (2 * (bottom-top))
    horizontal = "to the right" if x > 18/640 else "to the left" if x < -18/640 else ""
    vertical = "above" if y < -.04 else "below" if y > .04 else ""
    directions = " and ".join(filter(None, (vertical, horizontal)))
    return f"{directions} of center" if horizontal else f"{vertical} center" if vertical else "near center"


class OperatorRuntime:
    def __init__(self, camera, port=None, backend="auto"):
        self.camera, self.port, self.backend_option = camera, port, backend
        self.frames = CameraBuffer()
        self.stop = Event()
        self.prepare_demo = False
        self.commands, self.events = Queue(), Queue()
        self.guard = Lock()
        self.request = Request(0, "", None, False)
        self.latest_result = None
        self.latest_scene = None
        self.latest_held = None
        self.held_capture = None
        self.held_result = None
        self.hand_available = False
        self.hand_observation = None
        self.stats = {"state": "IDLE"}
        self.overlay_frame = None
        self.tracked_frame = None
        self.backend = "Loading Grounding DINO"
        self.camera_error = ""
        self.workers = []
        self.tracker = ObjectTracker()
        self.scene = ObjectTracker()
        self.scene_passes = 0
        self.scene_at = None
        self.scene_frame = None
        self.query_action = None
        self.referent = ""
        self.held_referent = ""
        self.prefer_grip = False
        self.voice_token = None
        self.notice = ""
        self.outcome = None
        self.search_started = None
        self.checked_crops = set()
        self.center_since = None
        self.center_id = None
        self.phrase = ""
        self.revision = self.observations = 0
        self.state = "IDLE"
        self.last_seen = self.last_zone = self.lost_at = None
        self.locked_at = 0.0
        self.latency = None
        self.last_frame = -1
        self._flow_at = 0.0
        self._result_at = None
        self.survey_done = False
        self.manual_selection = False
        self.pose_ready_at = 0.0
        self.follow_ready_at = 0.0
        self.last_steered_frame = -1
        self.pan_action = ""
        self.measurements = {}
        self.head = self.pan = None
        self.motor_attempted = False
        self.paused = False
        self.selected_id = None
        self.roi_only = False
        self.crop = None
        self.wall_offset = time() - monotonic()

    def event(self, kind, message):
        self.events.put(
            (kind, str(message), datetime.now().astimezone().isoformat(timespec="milliseconds"))
        )

    def start(self, prepare_voice=None):
        self.prepare_demo = prepare_voice is not None
        tasks = [
            ("camera", self._capture),
            ("inference", self._infer),
            ("hands", self._hands),
            ("tracking", self._control),
        ]
        if prepare_voice is not None:
            tasks.append(("speech-model", lambda: self._prepare_model("Whisper speech model", prepare_voice)))
        for name, work in tasks:
            thread = Thread(target=work, name="robot-eye-" + name, daemon=True)
            self.workers.append(thread)
            thread.start()

    def _prepare_model(self, name, prepare):
        if self.stop.is_set():
            return
        try:
            prepare()
        except Exception as exc:
            self.event("engine", f"{name} warmup unavailable: {exc}")
        else:
            if not self.stop.is_set():
                self.event("ready", f"{name} ready")

    def close(self):
        self.stop.set()
        for worker in self.workers:
            worker.join(timeout=3)

    def command(self, action, payload=None, frame=None):
        self.commands.put((action, payload, frame))

    def fresh_exposure(self):
        """Return the latest raw camera frame, independently of displayed overlays."""
        frame, _ = self.frames.read()
        return frame if frame is not None and monotonic() - frame.stamp <= 1 else None

    def snapshot(self):
        frame, fps = self.frames.read()
        with self.guard:
            data = dict(self.stats, fps=fps, backend=self.backend, camera=f"Camera {self.camera}")
            if data.get("candidates") and self.overlay_frame is not None:
                frame = self.overlay_frame
        if frame is not None and monotonic() - frame.stamp > 1:
            data.update(
                box=None,
                candidates=[],
                confidence=None,
                fps=0.0,
                answer=data.get("answer", "") if data.get("search_outcome") == "INCOMPLETE" else "",
                guidance="Camera stream interrupted",
            )
            if data.get("target_id") is not None and not data.get("search_outcome"):
                data["state"] = "LOST"
        return frame, data

    def _capture(self):
        cap = None
        try:
            cap, image = open_camera(cv2, self.camera, wide=True, full=True)
            self.event("camera", f"Camera {self.camera} open · {image.shape[1]} × {image.shape[0]}")
            while not self.stop.is_set():
                self.frames.put(image, monotonic())
                ok, image = cap.read()
                if not ok or image is None:
                    raise RuntimeError(
                        "Camera stopped returning images. Reconnect it and reopen the console."
                    )
        except Exception as exc:
            self.camera_error = str(exc)
            self.event("error", exc)
        finally:
            if cap is not None:
                cap.release()

    def _hands(self):
        """Track hands on new camera frames independently of scene-model latency."""
        try:
            from operator_hands import HandLocator
            locator = HandLocator()
            if locator.error:
                raise RuntimeError(locator.error)
        except Exception as exc:
            self.event("engine", f"Hand tracking uses the scene model: {exc}")
            return
        try:
            with self.guard:
                self.hand_available = True
            seen = None
            while not self.stop.wait(.008):
                with self.guard:
                    job = self.request
                    capture = self.held_capture
                pinned = capture[1] if job.identify and capture and capture[0] == job.revision else None
                needs_hand = job.identify or job.phrase == "hand" or grip_searchable(job.phrase)
                if not needs_hand or (not job.ready and pinned is None):
                    continue
                frame = pinned if pinned is not None else self.frames.read()[0]
                if frame is None or seen == (job.revision, frame.seq):
                    continue
                seen = job.revision, frame.seq
                start = monotonic()
                boxes = locator.detect(frame.image)
                elapsed = (monotonic() - start) * 1000
                with self.guard:
                    if job.revision == self.request.revision:
                        self.hand_observation = (job.revision, frame, boxes)
                        if job.phrase == "hand":
                            self.latest_result = (job, frame, boxes, elapsed)
        except Exception as exc:
            self.event("engine", f"Hand tracking uses the scene model: {exc}")
        finally:
            with self.guard:
                self.hand_available = False
                self.hand_observation = None
            close = getattr(locator, "close", None)
            if close:
                close()

    def _infer(self):
        try:
            engine = OpenVision(backend=self.backend_option)
            with self.guard:
                self.backend = engine.backend
            self.event("engine", engine.backend)
            if engine.fallback_reason:
                self.event("engine", engine.fallback_reason)
            used = None
            last_scene = 0.0
            last_focus_revision = None
            scene_available = True
            held_reader = None
            if self.prepare_demo:
                held_reader = HeldObjectRecognizer(engine)
                self._prepare_model("CLIP held-object verifier", held_reader.grip.prepare)
            answered_revision = None
            pending_held = None
            last_held_sample = None
            while not self.stop.wait(0.012):
                with self.guard:
                    job = self.request
                    hands = self.hand_observation
                    hand_engine = self.hand_available
                    fast_hand = hand_engine and job.phrase == "hand"
                    capture = self.held_capture
                frame, _ = self.frames.read()
                pinned = capture[1] if job.identify and capture and capture[0] == job.revision else None
                if job.identify and (job.ready or pinned is not None) and answered_revision != job.revision:
                    if hand_engine:
                        if not hands or hands[0] != job.revision or (pinned is not None and hands[1].seq != pinned.seq):
                            continue
                        # Name the item in exactly the frame in which the hand was seen.
                        _, frame, hand_boxes = hands
                    elif pinned is not None:
                        frame = pinned
                    if frame is None or (last_held_sample is not None and last_held_sample[0] == job.revision
                                         and frame.seq <= last_held_sample[1]):
                        continue
                    if pinned is not None:
                        with self.guard:
                            if self.held_capture is not capture:
                                continue
                            self.held_capture = None
                        self.event("capture", f"Checking frame {frame.seq} from when you submitted the question.")
                    last_held_sample = used = job.revision, frame.seq
                    begin = monotonic()
                    try:
                        if held_reader is None:
                            held_reader = HeldObjectRecognizer(engine)
                        if not hand_engine:
                            hand_boxes = engine.detect(frame.image, "hand")
                        reply = held_reader.identify(frame.image, hand_boxes)
                        item = reply.detections[0] if reply.state == "detected" and reply.detections else None
                        if item and item.label not in KNOWN_CROP_LABELS:
                            # An open-vocabulary label must persist on the same item
                            # across two exposures before we announce it to the user.
                            confirmed = (pending_held is not None and pending_held[0] == job.revision
                                         and pending_held[1].label == item.label
                                         and intersection_over_union(pending_held[1].box, item.box) >= .15)
                            pending_held = (job.revision, item)
                            if not confirmed:
                                reply = HeldResult("checking", "Checking the item in your hand…")
                        else:
                            pending_held = None
                    except Exception as exc:
                        reply = HeldResult("error", "Object recognition is unavailable. Please try again.")
                        self.event("error", f"Held-object recognition: {exc}")
                    if reply.state in ("detected", "error"):
                        answered_revision = job.revision
                    with self.guard:
                        if job.revision == self.request.revision:
                            self.latest_held = job, frame, reply, (monotonic() - begin) * 1000
                    continue
                if frame is None or used == (job.revision, frame.seq):
                    continue
                browse = (
                    scene_available
                    and job.scene_ready
                    and (
                        not job.ready or fast_hand
                        or (last_focus_revision == job.revision and monotonic() - last_scene >= 3.0)
                    )
                )
                if not browse and (not job.ready or fast_hand or job.identify):
                    continue
                used = job.revision, frame.seq
                begin = monotonic()
                if browse:
                    try:
                        detections = engine.discover(frame.image)
                    except Exception as exc:
                        self.event(
                            "error",
                            f"Scene discovery unavailable: {exc}. Typed search is still available.",
                        )
                        scene_available = False
                        continue
                    last_scene = monotonic()
                    with self.guard:
                        if job.revision == self.request.revision:
                            self.latest_scene = (job, frame, detections, (last_scene - begin) * 1000)
                    continue
                last_focus_revision = job.revision
                try:
                    hint_options = {}
                    if (grip_searchable(job.phrase) and hands and hands[0] == job.revision
                            and abs(frame.stamp - hands[1].stamp) <= .35 and len(hands[2]) == 1):
                        frame = hands[1]
                        used = job.revision, frame.seq
                        hint_options["hand_box"] = hands[2][0].box
                        if job.prefer_grip:
                            hint_options["prefer_grip"] = True
                    detections = engine.detect(
                        frame.image, job.phrase, scan_index=job.crop, recovery=job.recovery,
                        **hint_options,
                    )
                except ValueError as exc:
                    self.event("command", exc)
                    while not self.stop.wait(0.05):
                        with self.guard:
                            if self.request.revision != job.revision:
                                break
                    continue
                latency = (monotonic() - begin) * 1000
                with self.guard:
                    self.backend = engine.backend
                    if job.revision == self.request.revision:
                        self.latest_result = (job, frame, detections, latency)
        except Exception as exc:
            with self.guard:
                self.backend = "Detector unavailable"
            self.event("error", f"Detector: {exc}")

    def _set_state(self, state):
        if state != self.state:
            self.state = state
            self.event(state, self.phrase or "Passive monitoring")

    def _restart(self, phrase, held_frame=None):
        self.revision += 1
        with self.guard:
            self.held_capture = (self.revision, held_frame) if held_frame is not None else None
        self.phrase = phrase
        self.tracker.reset()
        self.measurements.clear()
        self.held_result = None
        self.notice = ""
        self.outcome = self.search_started = self.center_since = self.center_id = None
        if phrase and self.query_action == "find":
            self.search_started = monotonic()
        self.checked_crops.clear()
        self.tracked_frame = None
        self.roi_only = False
        self.selected_id = self.last_seen = self.last_zone = self.lost_at = None
        self.latency = None
        self.observations = 0
        self._result_at = None
        self.crop = None
        self.pan = None
        self.pan_action = ""
        self.follow_ready_at = 0.0
        if self.head is None:
            self.motor_attempted = False
        self.survey_done = False
        self.manual_selection = False
        self._set_state("SEARCHING" if phrase else "IDLE")

    def _select_scene(self, view, frame):
        self._restart(view.label)
        self.query_action = "track"
        self.referent, self.held_referent, self.prefer_grip = view.label, "", False
        detection = Detection(view.label, view.confidence, view.box)
        chosen = self.tracker.update(frame.image, [detection], frame.stamp)
        if chosen:
            self.tracker.lock(chosen[0].id)
            self.selected_id = chosen[0].id
            self.tracked_frame = frame
            self.locked_at = monotonic()
            self.manual_selection = self.survey_done = True
            self._set_state("LOCKED")

    def _command(self, action, payload, frame):
        if action == "voice_submit":
            self.voice_token, payload = payload
            action = "submit"
        elif action != "pause":
            self.voice_token = None
        if action in ("submit", "track", "find", "reset"):
            text = (payload or self.phrase) if action == "reset" else payload
            if not text:
                return
            if action == "reset" and self.roi_only:
                self._restart("")
                self.event("command", "Select a fresh region in the camera window.")
                return
            was_gripped = self.prefer_grip if action == "reset" else pickup_context(text)
            verb, phrase = normalize_query(text, self.referent)
            if verb == "retry":
                if self.query_action not in ("identify", "find", "track") or not self.phrase:
                    raise ValueError("What should I try again? Ask a question or name an object.")
                verb, phrase = self.query_action, self.phrase
                was_gripped = self.prefer_grip
                action = "submit"
            if verb in ("stop", "remember"):
                self._restart("")
                self.query_action = None
                if verb == "remember":
                    self.referent = self.held_referent = phrase
                    self.notice = f'I’ll remember the {phrase}. Say “follow it” or “find it”.'
                else:
                    self.notice = "Tracking and search stopped."
                self.event("command", self.notice)
                return
            self.query_action = "identify" if verb == "identify" else (
                (self.query_action or verb)
                if action == "reset"
                else verb
                if action == "submit"
                else action
            )
            self.event("command", f"{self.query_action.upper()} · {phrase}")
            self._restart(phrase, held_frame=frame if self.query_action == "identify" else None)
            self.prefer_grip = self.query_action == "track" and (was_gripped or self.held_referent == phrase)
            self.referent = "" if self.query_action == "identify" else phrase
            if self.query_action == "identify":
                self.held_referent = ""
            elif was_gripped:
                self.held_referent = phrase
            elif phrase != self.held_referent:
                self.held_referent = ""
            # A currently visible recognition can seed the named tracker immediately.
            # The next focused inference independently checks it against the command.
            last = self.scene_frame
            if last is not None and monotonic() - last.stamp <= 0.5 and not (
                phrase == "hand" and self.hand_available
            ):
                visible = [v for v in self.scene.visible if matches_query(v.label, phrase)]
                if visible and not self.prefer_grip:
                    self.tracker.update(
                        last.image,
                        [Detection(v.label, v.confidence, v.box) for v in visible],
                        last.stamp,
                    )
                    self.tracked_frame = last
        elif action == "clear":
            self._restart("")
            self.query_action = None
            self.referent = self.held_referent = ""
            self.prefer_grip = False
            self.event("command", "Cleared target")
        elif action == "pause":
            self.paused = not self.paused
            self.pan = None
            self.survey_done = False
            self.revision += 1
            self.event("motor", "Pan paused" if self.paused else "Desk survey enabled")
        elif action in ("select_id", "lock", "roi") and frame is not None:
            visible = self.tracker.visible
            scene_frame = self.scene_frame
            if scene_frame is not None and monotonic() - scene_frame.stamp <= 1:
                background = self.scene.visible
                chosen_scene = None
                if action == "select_id":
                    chosen_scene = next((v for v in background if f"scene:{v.id}" == payload), None)
                elif action == "lock" and not visible:
                    chosen_scene = max(background, key=lambda v: v.confidence, default=None)
                elif action == "roi" and not visible and background:
                    candidate = max(background, key=lambda v: intersection_over_union(v.box, payload))
                    if intersection_over_union(candidate.box, payload) >= 0.5:
                        chosen_scene = candidate
                if chosen_scene:
                    self._select_scene(chosen_scene, scene_frame)
                    return
            if action == "roi":
                ident = self.tracker.lock_roi(frame.image, payload, frame.stamp)
                self.tracked_frame = frame
                chosen = self.tracker.get(ident)
                if chosen.last_detected is None:
                    self.phrase, self.roi_only = chosen.label, True
            else:
                if action == "select_id":
                    chosen = next((t for t in visible if t.id == payload), None)
                else:
                    chosen = next((t for t in visible if t.id == self.selected_id), None)
                    chosen = chosen or max(visible, key=lambda t: t.confidence, default=None)
                if chosen is None or not self.tracker.lock(chosen.id):
                    self.event(
                        "selection", "No visible box at selection. Drag a rectangle to select a region."
                    )
                    return
                ident = chosen.id
            if chosen.last_detected is not None:
                self.phrase, self.roi_only = chosen.label, False
            self.query_action = "track"
            self.notice, self.outcome = "", None
            self.held_result = None
            self.referent, self.held_referent, self.prefer_grip = self.phrase, "", False
            self.revision += 1
            self.pan = None
            self.survey_done = True
            self.manual_selection = True
            self.selected_id = ident
            self.locked_at = monotonic()
            self.event("selection", f"Locked ID-{ident:02d}")
            self._set_state("LOCKED")

    def _control(self):
        try:
            while not self.stop.wait(0.012):
                frame, _ = self.frames.read()
                while True:
                    try:
                        action, value, clicked_frame = self.commands.get_nowait()
                    except Empty:
                        break
                    try:
                        self._command(action, value, clicked_frame or frame)
                    except ValueError as exc:
                        if action in ("voice_submit", "submit", "track", "find", "reset"):
                            self._restart("")
                            self.query_action = None
                        self.notice = str(exc)
                        self.event("command", exc)
                now = monotonic()
                fresh_camera = frame is not None and now - frame.stamp < 1
                hand_follow = self.phrase == "hand" and self.query_action == "track"
                motor_query = (desk_motor_query(self.phrase) or hand_follow) and not self.roi_only
                needs_survey = (
                    self.phrase
                    and self.query_action != "identify"
                    and (self.phrase != "hand" or self.lost_at is not None and self.head is not None)
                    and not self.roi_only
                    and not self.paused
                    and not self.survey_done
                    and not self.outcome
                    and self.observations
                    and self.state == "SEARCHING"
                    and (self.lost_at is None or now - self.lost_at >= PICKUP_RECOVERY_SECONDS)
                )
                if (
                    self.port
                    and not self.motor_attempted
                    and not self.paused
                    and not self.manual_selection
                    and not self.outcome
                    and fresh_camera
                    and (
                        (motor_query and (self.state in ("LOCKED", "TRACKING")
                                          or (not hand_follow and self.observations)))
                        or (needs_survey and not any(
                            not cut_off(v.box, frame.image.shape) for v in self.tracker.visible
                        ))
                    )
                ):
                    self.motor_attempted = True
                    try:
                        self.head = Head(
                            self.port, pan_limits=(PAN_STOPS[0], PAN_STOPS[-1]), tilt_limits=(90, 90)
                        )
                        self.head.light_off()
                        self.head.center()
                        self.scene.reset()
                        self.scene_frame = None
                        # An Uno reset can physically move the camera to home.
                        # Reacquire at that pose before consuming an old box.
                        self.tracker.reset()
                        self.measurements.clear()
                        self.tracked_frame = self.selected_id = None
                        self.lost_at = None
                        self._set_state("SEARCHING")
                        self.revision += 1
                        now = monotonic()
                        self.pose_ready_at = now + 0.26
                        self.event("motor", f"{self.port} acknowledged center · pan 90°–148°")
                    except Exception as exc:
                        self._motor_error(exc)
                if self.head and needs_survey and self.pan is None:
                    self.pan = DeskPan(self.head.pan, now, view_samples=2,
                                       search_timeout=FIND_TIMEOUT if self.query_action == "find" else 240)
                fresh_camera = frame is not None and now - frame.stamp < 1
                surveying = (
                    self.pan and self.state in ("SEARCHING", "LOST") and not self.paused and fresh_camera
                )
                if surveying:
                    try:
                        step = self.pan.tick(self.head.pan, now)
                        if step.pan is not None:
                            self.revision += 1
                            self.scene.reset()
                            self.scene_frame = None
                            self.head.angles(step.pan, 90)
                            self.pose_ready_at = monotonic() + 0.26
                        if self.pan.phase == "finished":
                            reason = self.pan.reason
                            self.pan = None
                            self.survey_done = True
                            self.event("motor", f"Desk sweep ended · {reason}")
                            if self.query_action == "find":
                                scope = ("in the desk range I checked" if reason == "range_searched"
                                         else "before the search timed out")
                                if self.last_seen is None:
                                    self._finish_find("NOT FOUND", f"I couldn’t find the {self.phrase} {scope}.")
                                else:
                                    self._finish_find("FOUND", f"I saw the {self.phrase} earlier, then lost it {scope}.")
                    except Exception as exc:
                        self._motor_error(exc)
                settled = (
                    fresh_camera
                    and frame.stamp >= self.pose_ready_at
                    and (not surveying or not self.pan or self.pan.should_observe)
                )
                with self.guard:
                    result, self.latest_result = self.latest_result, None
                    background, self.latest_scene = self.latest_scene, None
                    held, self.latest_held = self.latest_held, None
                if held and held[0].revision == self.revision and self.query_action == "identify":
                    job, source, reply, elapsed = held
                    if self.held_result is None or self.held_result.answer != reply.answer:
                        self.event("answer", reply.answer)
                    self.held_result = reply
                    if reply.state == "detected" and reply.detections:
                        self.referent = self.held_referent = reply.detections[0].label
                    result = job, source, reply.detections, elapsed
                if frame and now - frame.stamp < 1:
                    scene_update = settled and background and background[0].revision == self.revision
                    advance = frame.seq != self.last_frame and now - self._flow_at >= 0.055
                    if scene_update:
                        _, source, boxes, scene_latency = background
                        aligned = reproject_detections(
                            source.image, frame.image, boxes, self.frames.between(source.seq, frame.seq)
                        )
                        interval = (
                            now - self.scene_at if self.scene_at is not None else scene_latency / 1000
                        )
                        self.scene.set_detector_interval(max(interval, scene_latency / 1000))
                        self.scene.update(frame.image, aligned, frame.stamp)
                        self.scene_at, self.scene_frame = now, frame
                        self.scene_passes += 1
                        if not self.phrase:
                            self.latency = scene_latency
                    elif settled and (advance or result) and self.scene.visible:
                        self.scene.follow_frame(frame.image, frame.stamp)
                        self.scene_frame = frame
                    if settled and result and result[0].revision == self.revision:
                        job, source, boxes, self.latency = result
                        aligned = reproject_detections(
                            source.image, frame.image, boxes, self.frames.between(source.seq, frame.seq)
                        )
                        cadence = (now - self._result_at) if self._result_at is not None else 0.0
                        self.tracker.set_detector_interval(max(self.latency / 1000, cadence))
                        self._result_at = now
                        views = self.tracker.update(frame.image, aligned, frame.stamp)
                        if job.identify and aligned and views:
                            chosen = max(views, key=lambda v: v.confidence)
                            self.tracker.lock(chosen.id)
                            self.selected_id = chosen.id
                        self.measurements = {
                            view.id: self.measurements.get(view.id, 0) + 1
                            for view in views
                            if view.last_detected == frame.stamp
                        }
                        self.tracked_frame = frame
                        self.last_frame = frame.seq
                        self.observations += 1
                        observed_ids = {
                            view.id
                            for view in self.tracker.visible
                            if self.phrase == "hand" or self.tracker.locked_id is not None
                            or self._confirmed_case_edge(view)
                            or not cut_off(view.box, frame.image.shape)
                        }
                        target_seen = (
                            self.tracker.locked_id in observed_ids
                            if self.tracker.locked_id is not None
                            else bool(observed_ids)
                        )
                        if surveying and self.pan and not target_seen:
                            self.pan.observe(self.head.pan, None, frame.image.shape[1], now)
                        if not target_seen:
                            self.checked_crops.add(job.crop)
                        else:
                            self.checked_crops.clear()
                    elif (advance or scene_update) and self.phrase:
                        if self.roi_only and not self.tracker.visible:
                            self.tracker.update(frame.image, [], frame.stamp)
                        else:
                            self.tracker.follow_frame(frame.image, frame.stamp)
                        self.last_frame, self._flow_at = frame.seq, now
                        self.tracked_frame = frame
                    elif not self.phrase and (advance or scene_update):
                        self.last_frame, self._flow_at = frame.seq, now
                self._publish(frame, now, settled)
        except Exception as exc:
            self.event("error", f"Tracking stopped: {exc}")
            with self.guard:
                self.stats.update(state="LOST", guidance=str(exc), box=None, candidates=[])
                self.request = Request(self.revision + 1, "", None, False)
        finally:
            if self.head:
                self.head.close()

    def _motor_error(self, exc):
        if self.head is not None:
            self.head.close()
        self.head = self.pan = None
        self.event("motor", f"Visual search active · {exc}")

    def _follow_object(self, view, frame, now):
        width = frame.image.shape[1]
        x1, _, x2, _ = view.box
        error = (x1 + x2 - width) / 2
        target, step = pan_target(self.head.pan, error, width)
        max_age = .45 if view.label == "hand" else 2.0
        if view.last_detected is None or now - view.last_detected > max_age:
            return "Holding for visual confirmation", error
        if not step:
            return "Horizontal center · holding pan", error
        if target == self.head.pan:
            return f"At {target}° pan limit · watching target", error
        direction = "right" if error > 0 else "left"
        if (frame.stamp >= self.follow_ready_at and self.tracked_frame is not None
                and self.tracked_frame.seq == frame.seq and frame.seq != self.last_steered_frame):
            try:
                self.head.angles(target, 90)
            except (OSError, RuntimeError, TimeoutError) as exc:
                self._motor_error(exc)
                return "Pan unavailable · tracking in the image", None
            self.last_steered_frame = frame.seq
            self.follow_ready_at = monotonic() + SETTLE_TIME
            self.event("motor", f"Follow {view.label} · pan {target}° · horizontal error {error:+.0f} px")
        return f"Panning {direction} to center {view.label}", error

    def _finish_find(self, outcome, message):
        if self.outcome:
            return
        self.outcome = outcome
        self.notice = message
        self.pan = None
        self.survey_done = True
        self.revision += 1
        self.event("answer", message)

    def _confirmed_case_edge(self, view):
        # A picked-up case may enter through the image border. Two independent
        # focused detections let the motor bring the visible portion into view.
        return ((self.phrase == "pencil case" or self.phrase.endswith(" pencil case"))
                and self.measurements.get(view.id, 0) >= 2)

    def _target_feedback(self, current, frame, crop, pan_action, now):
        """Report only what this view and completed detector passes actually establish."""
        finding = self.query_action == "find"
        label = current.label if current else self.phrase
        subject = "your hand" if label == "hand" else f"the {label}"
        fresh = (current is not None and current.last_detected is not None
                 and now - current.last_detected <= (.45 if label == "hand" else 2.0))
        if fresh and centered_in_view(current.box, crop):
            if self.center_since is None or self.center_id != current.id:
                self.center_since, self.center_id = frame.stamp, current.id
            if frame.stamp - self.center_since >= CENTER_DWELL:
                if finding:
                    self._finish_find("FOUND", f"I found {subject} in the middle of the frame.")
                return f"I'm following {subject}. It's in the middle of the frame."
        else:
            self.center_since = self.center_id = None

        timed_out = self.search_started is not None and now - self.search_started >= FIND_TIMEOUT
        if finding and timed_out:
            if self.last_seen is not None:
                self._finish_find("FOUND", f"I saw {subject}, but couldn’t keep it centered before the search ended.")
            else:
                self._finish_find("NOT FOUND", f"I couldn’t find {subject} before the search timed out.")
        if current and fresh:
            where = displayed_position(current.box, crop)
            limited = "pan limit" in pan_action
            can_steer = (self.head is not None and not self.paused and not self.roi_only
                         and (desk_motor_query(self.phrase) or self.phrase == "hand"))
            if limited:
                message = f"I see {subject} {where}. The camera has reached its pan limit."
            elif not centered_in_view(current.box, crop) and (
                not can_steer or pan_action.startswith("Horizontal center")
            ):
                message = f"I see {subject} {where} in the frame."
            else:
                if pan_action.startswith("Panning "):
                    return f"I see {subject}. Moving the camera to center it…"
                return f"I see {subject}. Checking its position in the frame…"
            if finding and (self.head or self.motor_attempted or not self.port or self.paused
                            or not desk_motor_query(self.phrase)):
                self._finish_find("FOUND", message)
            return message
        stationary = not self.port or (self.head is None and self.motor_attempted) or label == "hand"
        if stationary and self.checked_crops.issuperset(range(10)):
            if finding:
                self._finish_find("NOT FOUND", f"I couldn’t find {subject} in this camera view.")
            return f"I couldn’t find {subject} in this camera view. I’ll keep looking."
        if self.survey_done:
            return f"I couldn’t find {subject} in the desk range I checked. Watching this view."
        return f"Looking for {subject} in this view…" if not self.pan else f"Searching the desk for {subject}…"

    def _publish(self, frame, now, settled):
        if self.query_action == "find" and self.search_started is not None and not self.outcome:
            timed_out = now - self.search_started >= FIND_TIMEOUT
            if self.camera_error or self.backend == "Detector unavailable":
                self._finish_find("INCOMPLETE", "I couldn’t check the scene. The camera or object detector is unavailable.")
            elif timed_out and (not self.observations or frame is None or now - frame.stamp > 1):
                self._finish_find("INCOMPLETE", "I couldn’t finish the search with a fresh camera reading.")
        views = self.tracker.visible if frame is not None and now - frame.stamp < 1 and settled else []
        if self.head and self.pose_ready_at and not self.roi_only:
            views = [v for v in views if v.last_detected is not None and v.last_detected >= self.pose_ready_at]
        if self.outcome in ("NOT FOUND", "INCOMPLETE"):
            views = []
        confirmed = [v for v in views if v.confidence >= 0.65 or self.measurements.get(v.id, 0) >= 2]
        check_next_view = bool(
            (self.head or (self.port and not self.motor_attempted))
            and self.phrase != "hand"
            and not self.paused
            and not self.survey_done
            and self.tracker.locked_id is None
            and not self.manual_selection
        )
        if check_next_view:
            # A partial grip at the edge can be visible several stops before the whole pen.
            confirmed = [v for v in confirmed if self._confirmed_case_edge(v) or not cut_off(v.box, frame.image.shape)]
        if ((self.phrase == "hand" and self.hand_available or desk_motor_query(self.phrase))
                and not self.manual_selection
                and self.tracker.locked_id is not None and len(confirmed) == 1
                and all(v.id != self.tracker.locked_id for v in views)
                and self.measurements.get(confirmed[0].id, 0) >= 2):
            # A different viewpoint can change appearance. Use the one confirmed
            # match for a typed request, keeping its actual ID in the display.
            self.tracker.lock(confirmed[0].id)
            self.selected_id = confirmed[0].id
        if self.phrase and not self.outcome and self.tracker.locked_id is None and confirmed:
            best = max(confirmed, key=lambda t: t.confidence)
            self.tracker.lock(best.id)
            self.selected_id = best.id
        ident = self.tracker.locked_id
        current = next((v for v in views if v.id == ident), None)
        if self.outcome:
            self._set_state(self.outcome)
        elif current is not None:
            self.pan = None
            if self.state not in ("LOCKED", "TRACKING"):
                if not self.manual_selection:
                    self.survey_done = False
                self.locked_at = now
                self.event("acquire", f"ID-{ident:02d} · {current.label}")
            self.lost_at = None
            self.last_seen = datetime.fromtimestamp(self.wall_offset + current.last_seen).strftime(
                "%H:%M:%S"
            )
            self.last_zone = location(current.box, frame.image.shape)
            self._set_state("LOCKED" if now - self.locked_at < 0.95 else "TRACKING")
        elif self.query_action == "identify" and self.held_result and self.held_result.state == "detected":
            self._set_state("ANSWERED")
        elif ident is not None:
            if self.lost_at is None:
                self.lost_at = now
            self._set_state("LOST" if now - self.lost_at < 0.8 else "SEARCHING")
        just_lost = self.lost_at is not None and now - self.lost_at < PICKUP_RECOVERY_SECONDS
        self.crop = (
            (self.observations - 1) % 10
            if self.observations and current is None and not just_lost
            else None
        )
        if current:
            guidance = "In view · " + self.last_zone.lower()
        elif self.roi_only:
            guidance = "Searching for the selected appearance"
        elif check_next_view and views and all(cut_off(v.box, frame.image.shape) for v in views):
            guidance = "Partial object at frame edge · checking next desk view"
        elif self.phrase and self.crop is not None:
            guidance = f"Scan {self.crop + 1}/10 · {DIRECTIONS[self.crop % 5]}"
        else:
            guidance = "Checking full frame" if self.phrase else "Recognizing visible objects"
        pan_error = None
        pan_action = ""
        if self.paused:
            pan_action = "Pan paused"
        elif (desk_motor_query(self.phrase) or self.phrase == "hand" and self.query_action == "track") and not self.roi_only and self.port and not self.outcome:
            if self.head is None:
                pan_action = "Pan unavailable" if self.motor_attempted else "Preparing desk search"
            elif current is not None and frame is not None and settled:
                pan_action, pan_error = self._follow_object(current, frame, now)
            elif self.pan:
                pan_action = "Scanning desk for " + self.phrase
            elif self.survey_done:
                pan_action = "Desk range checked · watching this view"
            else:
                pan_action = "Looking for " + self.phrase
        if self.head:
            guidance += f" · pan {self.head.pan}°"
        identifying = self.query_action == "identify"
        scene_visible = (
            self.scene.visible
            if not identifying and settled and self.scene_frame is not None and now - self.scene_frame.stamp < 1
            else []
        )
        foreground = [
            dict(
                id=v.id,
                label=v.label,
                box=v.box,
                confidence=v.confidence if v.last_detected is not None else None,
                is_match=v.id == ident or (v in confirmed and matches_query(v.label, self.phrase)),
            )
            for v in views
        ]
        background = [
            v
            for v in scene_visible
            if not (self.phrase == "hand" and self.hand_available and v.label == "hand")
            and not any(intersection_over_union(v.box, other.box) >= 0.55 for other in views)
        ]
        candidates = foreground + [
            dict(
                id=f"scene:{v.id}",
                label=v.label,
                confidence=v.confidence,
                box=v.box,
                is_match=matches_query(v.label, self.phrase),
            )
            for v in background
        ]
        answer = self.notice
        held_state = self.held_result.state if identifying and self.held_result else None
        display_crop = None
        if identifying:
            answer = self.held_result.answer if self.held_result else "Looking at your hand…"
            guidance = "Answer captured" if held_state == "detected" else "Show your hand and the item together"
        elif self.query_action in ("find", "track") and self.phrase and frame is not None and not self.roi_only:
            if current is not None:
                display_crop = follow_crop(frame.image.shape, current.box)
            if not self.outcome:
                if self.query_action == "find" and self.phrase in ("tools", "tool") and confirmed:
                    matches = [v for v in confirmed if matches_query(v.label, self.phrase)]
                    if matches:
                        self._finish_find("FOUND", location_answer(self.phrase, matches, frame.image.shape))
                if not self.outcome:
                    answer = self._target_feedback(current, frame, display_crop, pan_action, now)
            answer = self.notice or answer
            if self.outcome:
                self._set_state(self.outcome)
                guidance = "Search complete"
                self.crop = None
                pan_action = "Holding position"
        with self.guard:
            self.request = Request(
                self.revision,
                self.phrase,
                self.crop,
                bool(self.phrase and settled and not self.outcome and not self.roi_only and held_state not in ("detected", "error")),
                recovery=ident is not None and not self.roi_only,
                scene_ready=bool(settled and not just_lost and not identifying),
                identify=identifying,
                prefer_grip=bool(self.prefer_grip and ident is None),
            )
            self.overlay_frame = self.tracked_frame if views else self.scene_frame
            self.stats = dict(
                state=self.state,
                query=self.phrase,
                query_action=self.query_action,
                voice_token=self.voice_token,
                reply_notice=bool(self.notice),
                following_centered=bool(self.query_action == "track" and frame is not None and
                                        self.center_since is not None and frame.stamp - self.center_since >= CENTER_DWELL),
                label=current.label if current else self.phrase,
                box=current.box if current else None,
                target_id=ident,
                selected_id=self.selected_id,
                confidence=current.confidence if current and current.last_detected is not None else None,
                trail=current.trail if current else [],
                velocity=current.velocity if current else None,
                candidates=candidates,
                answer=answer,
                search_outcome=self.outcome,
                display_crop=display_crop,
                held_state=(held_state or "checking") if identifying else None,
                scene_passes=self.scene_passes,
                latency_ms=self.latency,
                zone=self.last_zone,
                last_seen=self.last_seen,
                guidance=self.camera_error or guidance,
                motor=bool(self.head or (self.port and not self.motor_attempted)),
                motor_paused=self.paused,
                pan_deg=self.head.pan if self.head else None,
                pan_action=pan_action,
                pan_error_px=pan_error,
                scan=self.crop,
                observations=self.observations,
                settled=bool(settled),
                source=current.source if current else None,
            )
