"""Finite pan search over the tabletop and image-based centering of a confirmed object."""

from dataclasses import dataclass

from eye_logic import servo_step
from robot_eye import DEADBAND_PX, KP_PAN, PAN_SIGN


PAN_STOPS = (90, 106, 122, 138, 148)
VIEW_SAMPLES = 6
SEARCH_TIMEOUT = 70.0
CENTER_TIMEOUT = 45.0
STEP_INTERVAL = 0.12
SETTLE_TIME = 0.26
LOSS_SAMPLES = 8
LOSS_HOLD_TIME = 3.0
PARK_TIMEOUT = 10.0


def pan_target(pan, horizontal_error, image_width):
    """Use the bench calibration at any native camera resolution."""
    error = horizontal_error * 640 / image_width
    step = servo_step(error, KP_PAN, PAN_SIGN, DEADBAND_PX, 2)
    target = max(PAN_STOPS[0], min(PAN_STOPS[-1], pan + step))
    return target, step


@dataclass(frozen=True)
class PanAction:
    pan: int | None
    phase: str
    reset: bool = False


def _route(start):
    lower = [p for p in reversed(PAN_STOPS) if p < start]
    upper = [p for p in PAN_STOPS if p > start]
    return lower + upper if start - PAN_STOPS[0] <= PAN_STOPS[-1] - start else upper + lower


class DeskPan:
    """Supply acknowledged angle and monotonic seconds; tick before each fresh camera frame is used."""

    def __init__(self, pan, now, *, view_samples=VIEW_SAMPLES, search_timeout=SEARCH_TIMEOUT):
        if not PAN_STOPS[0] <= pan <= PAN_STOPS[-1]:
            raise ValueError("Desk pan must start within the bench travel range.")
        self.reason = ""
        self._now = now
        self._next_step = now
        self._reacquired = False
        self._best_view = None
        self._view_samples = view_samples
        self._search_timeout = search_timeout
        self.returning_to_view = False
        self._start_search(pan, now)

    def _start_search(self, pan, now):
        self.phase = "settling"
        self._route = iter(_route(pan))
        self._destination = pan
        self._ready_at = now + SETTLE_TIME
        self._deadline = now + self._search_timeout
        self._samples = self._missing = self._centered = 0
        self._missing_since = None
        self._centered_since = None
        self._motion_reference = None

    @property
    def should_observe(self):
        return self.phase in ("looking", "tracking", "centered") and self._now >= self._ready_at

    def _finish(self, reason, *, reset=False):
        self.phase = "finished"
        self.returning_to_view = False
        self.reason = reason
        return PanAction(None, self.phase, reset=reset)

    def _end_search(self, pan, now, reason):
        if not self._reacquired or self._best_view is None:
            return self._finish(reason)
        # Revisit the acknowledged camera angle with the smallest observed horizontal error.
        # This is a parking position; the object may have moved since we saw it.
        self.returning_to_view = True
        self._destination = self._best_view[1]
        self.phase = "settling" if pan == self._destination else "moving"
        self._ready_at = now + SETTLE_TIME
        self._deadline = now + PARK_TIMEOUT
        return PanAction(None, self.phase)

    def _timeout(self, pan, now):
        if self.returning_to_view:
            return self._finish("park_timeout")
        if self.phase == "tracking":
            return self._finish("centering_timeout")
        return self._end_search(pan, now, "search_timeout")

    def tick(self, pan, now):
        """Advance a repositioning step, or announce that fresh inference may resume."""
        self._now = now
        if self.phase == "finished":
            return PanAction(None, self.phase)
        if self._deadline is not None and now >= self._deadline:
            return self._timeout(pan, now)
        if self.phase == "moving" and now >= self._next_step:
            target = pan + max(-2, min(2, self._destination - pan))
            self._next_step = now + STEP_INTERVAL
            if target == self._destination:
                self.phase = "settling"
                self._ready_at = now + SETTLE_TIME
            return PanAction(target if target != pan else None, self.phase)
        if self.phase == "settling" and now >= self._ready_at:
            if self.returning_to_view:
                return self._finish("last_confirmed_view", reset=True)
            self.phase = "looking"
            self._samples = 0
            return PanAction(None, self.phase, reset=True)
        return PanAction(None, self.phase)

    def observe(self, pan, answer, width, now):
        """Consume exactly one new perception result from this pose."""
        self._now = now
        if not self.should_observe:
            return PanAction(None, self.phase)
        if self._deadline is not None and now >= self._deadline:
            return self._timeout(pan, now)
        if answer is None or answer.state != "detected" or answer.match is None:
            if self.phase == "looking":
                self._samples += 1
                if self._samples >= self._view_samples:
                    self._destination = next(self._route, None)
                    if self._destination is None:
                        return self._end_search(pan, now, "range_searched")
                    self.phase = "moving"
            else:
                self.phase = "tracking"
                self._missing += 1
                if self._missing_since is None:
                    self._missing_since = now
                self._centered = 0
                self._centered_since = self._motion_reference = None
                if self._missing >= LOSS_SAMPLES and now - self._missing_since >= LOSS_HOLD_TIME:
                    if self._reacquired:
                        return self._finish("target_lost_again")
                    self._reacquired = True
                    self._start_search(pan, now)
            return PanAction(None, self.phase)

        if self.phase == "looking":
            self._deadline = now + CENTER_TIMEOUT
        self._missing = 0
        self._missing_since = None
        x1, _, x2, _ = answer.match.box
        error = ((x1 + x2) / 2 - width / 2) * 640 / width
        if self._best_view is None or abs(error) <= self._best_view[0]:
            self._best_view = (abs(error), pan)
        target, step = pan_target(pan, (x1 + x2 - width) / 2, width)
        if step == 0:
            self._centered += 1
            self._motion_reference = None
            if self._centered_since is None:
                self._centered_since = now
            if self._centered >= 3 and now - self._centered_since >= .4:
                self.phase = "centered"
                self._deadline = None
            else:
                self.phase = "tracking"
            return PanAction(None, self.phase)

        if self._deadline is None:
            self._deadline = now + CENTER_TIMEOUT
        self.phase = "tracking"
        self._centered = 0
        self._centered_since = None
        direction = 1 if step > 0 else -1
        if self._motion_reference is None or self._motion_reference[2] != direction:
            self._motion_reference = (pan, abs(error), direction)
        start_pan, start_error, _ = self._motion_reference
        if abs(pan - start_pan) >= 12:
            if start_error - abs(error) < 8:
                return self._finish("no_image_response")
            self._motion_reference = (pan, abs(error), direction)
        if target == pan:
            return self._finish("pan_limit")
        self._ready_at = now + SETTLE_TIME
        return PanAction(target, self.phase)
