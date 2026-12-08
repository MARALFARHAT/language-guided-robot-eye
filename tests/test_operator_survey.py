"""Drive the normal control loop with a simulated camera, detector mailbox, clock and head."""

import unittest
from itertools import pairwise
from unittest.mock import patch

import numpy as np

from eye_logic import Detection
from operator_runtime import OperatorRuntime


class Bench:
    box = (36, 24, 74, 54)

    def __init__(self, *, port=True, ticks=72):
        self.runtime = OperatorRuntime(0, port="simulated" if port else None)
        self.runtime.stop = self
        self.ticks = ticks
        self.tick = 0
        self.now = 100.0
        self.pan = 90
        self.moves = []
        self.samples = []
        self.proposals = []
        self.action = lambda bench: None
        self.visible = lambda bench: False
        self.score = lambda bench: 0.48
        self.blank = np.full((80, 110, 3), 125, np.uint8)
        self.texture = np.random.default_rng(10).integers(5, 255, (80, 110, 3), np.uint8)

    def light_off(self):
        pass

    def center(self):
        self.pan = 90

    def angles(self, pan, tilt):
        self.moves.append((self.tick, pan, tilt))
        self.pan = pan

    def close(self):
        pass

    def wait(self, timeout):
        run = self.runtime
        self.samples.append(
            (self.tick, self.pan, run.state, run.tracker.locked_id, run.stats.get("box"))
        )
        if self.tick >= self.ticks:
            return True
        self.tick += 1
        self.now = 100 + self.tick * 0.2
        self.action(self)
        visible = self.visible(self)
        image = self.blank.copy()
        if visible:
            left, top, right, bottom = self.box
            image[top:bottom, left:right] = self.texture[:bottom-top, :right-left]
        run.frames.put(image, self.now)
        frame, _ = run.frames.read()
        job = run.request
        if job.ready:
            score = self.score(self) if visible else 0
            detections = [Detection(job.phrase, score, self.box)] if score else []
            run.latest_result = job, frame, detections, 180.0
            self.proposals.append((self.tick, self.pan, score, job.recovery, job.crop))
        return False

    def go(self, prompt="find my pencil case"):
        self.runtime.command("submit", prompt)
        with (
            patch("operator_runtime.monotonic", side_effect=lambda: self.now),
            patch("operator_runtime.Head", return_value=self) as constructor,
        ):
            self.runtime._control()
        if not self.runtime.port:
            constructor.assert_not_called()
        errors = []
        while not self.runtime.events.empty():
            kind, msg, _ = self.runtime.events.get_nowait()
            if kind == "error":
                errors.append(msg)
        if errors:
            raise AssertionError(errors)


class SurveyTests(unittest.TestCase):
    def test_find_waits_for_center_dwell_then_parks_despite_later_motion(self):
        bench = Bench(ticks=95)
        bench.visible = lambda b: True
        bench.score = lambda b: .85
        answers = []

        def project_subject(b):
            answers.append((b.tick, b.runtime.stats.get("answer", ""), b.runtime.request.ready))
            center_pan = 106 if b.tick < 55 else 98
            x = 55 + 2 * (b.pan - center_pan)
            b.box = (x - 8, 29, x + 8, 48)

        bench.action = project_subject
        bench.go("find my pencil case")
        at_center = next(i for i, a, _ in answers if "middle of the frame" in a)
        self.assertGreater(at_center, 4)
        self.assertFalse(any(i >= at_center for i, _, _ in bench.moves))
        self.assertFalse(any(ready for i, _, ready in answers if i >= at_center))
        self.assertEqual(bench.runtime.stats["state"], "FOUND")

    def test_pan_limit_and_vertical_edge_are_never_called_centered(self):
        for box in ((78, 24, 96, 48), (48, 3, 62, 13)):
            with self.subTest(box=box):
                bench = Bench()
                bench.visible = lambda b: True
                bench.score = lambda b: .85
                bench.action = lambda b: setattr(b, "box", box)
                bench.go("find my pencil case")
                self.assertEqual(bench.runtime.stats["search_outcome"], "FOUND")
                self.assertNotIn("middle of the frame", bench.runtime.stats["answer"])
                self.assertFalse(bench.runtime.stats["following_centered"])

    def test_visible_desk_target_centers_then_follows_a_shift_and_holds(self):
        bench = Bench(ticks=105)
        bench.visible = lambda b: True
        bench.score = lambda b: .85

        def project_object(b):
            # Each degree of camera movement shifts the image two pixels.
            # After the first hold the operator moves the object to the right.
            center_pan = 105 if b.tick < 52 else 96
            x = 55 + 2 * (b.pan - center_pan)
            b.box = (x - 8, 29, x + 8, 48)

        bench.action = project_object
        bench.go("track the pen")
        first_hold = [s for s in bench.samples if 42 <= s[0] < 52]
        second_hold = [s for s in bench.samples if s[0] >= 94]
        for frames in (first_hold, second_hold):
            self.assertTrue(all(s[2] in ("LOCKED", "TRACKING") and s[4] for s in frames))
            for _, _, _, _, box in frames:
                self.assertLessEqual(abs((box[0] + box[2]) / 2 - 55), 3)
        self.assertEqual(first_hold[0][3], second_hold[0][3])
        self.assertFalse(any(42 <= tick < 52 or tick >= 94 for tick, _, _ in bench.moves))
        self.assertGreater(first_hold[0][1], second_hold[0][1])
        self.assertTrue(all(tilt == 90 for _, _, tilt in bench.moves))
        pans = [90] + [pan for _, pan, _ in bench.moves]
        self.assertTrue(all(90 <= pan <= 148 for pan in pans))
        self.assertTrue(all(abs(a - b) <= 2 for a, b in pairwise(pans)))

    def test_target_at_limit_can_later_move_back_into_range(self):
        bench = Bench(ticks=100)
        bench.visible = lambda b: True
        bench.score = lambda b: .85

        def project_object(b):
            # The first view would need an angle below the lower mechanical limit.
            # Later that very same object moves into the reachable desk area.
            center_pan = 84 if b.tick < 35 else 99
            x = 55 + 2 * (b.pan - center_pan)
            b.box = (x - 8, 29, x + 8, 48)

        bench.action = project_object
        bench.go("follow my pencil case")
        self.assertFalse(any(tick < 35 for tick, _, _ in bench.moves))
        self.assertTrue(any(tick >= 35 for tick, _, _ in bench.moves))
        self.assertLessEqual(abs(bench.pan - 99), 1)
        self.assertFalse(any(tick > 85 for tick, _, _ in bench.moves))

    def test_paused_visible_target_resumes_centering_from_its_current_position(self):
        bench = Bench(ticks=87)
        bench.visible = lambda b: True
        bench.score = lambda b: .85

        def paused_move(b):
            if b.tick in (16, 45):
                b.runtime.command("pause")
            center_pan = 90 if b.tick < 17 else 101
            x = 55 + 2 * (b.pan - center_pan)
            b.box = (x - 8, 29, x + 8, 48)

        bench.action = paused_move
        bench.go("track the pen")
        self.assertFalse(any(tick < 45 for tick, _, _ in bench.moves))
        self.assertTrue(any(tick >= 45 for tick, _, _ in bench.moves))
        self.assertLessEqual(abs(bench.pan - 101), 1)

    def test_switch_to_hand_holds_until_seen_then_follows_on_calibrated_axes(self):
        bench = Bench(ticks=65)
        bench.visible = lambda b: b.tick >= 23

        def change_query(b):
            if b.tick == 17:
                b.runtime.command("submit", "track my hand")
            x = 55 + 2 * (b.pan - 112)
            b.box = (x - 7, 17, x + 7, 43)

        bench.action = change_query
        bench.go("find the cup")
        self.assertTrue(any(tick < 17 for tick, _, _ in bench.moves))
        self.assertFalse(any(17 <= tick < 23 for tick, _, _ in bench.moves))
        self.assertTrue(any(tick > 23 for tick, _, _ in bench.moves))
        self.assertLessEqual(abs(bench.pan - 112), 1)
        self.assertTrue(all(tilt == 90 for _, _, tilt in bench.moves))
        self.assertEqual(bench.runtime.stats["label"], "hand")
        self.assertTrue(bench.runtime.stats["following_centered"])

    def test_search_continues_past_clipped_object_to_an_interior_view(self):
        bench = Bench(ticks=42)
        bench.visible = lambda b: True

        def simulate_view(b):
            b.box = (36, 24, 74, 80) if b.pan == 90 else (36, 24, 74, 54)

        bench.action = simulate_view
        bench.go("find something I can write with")
        acquired = [s for s in bench.samples if s[2] in ("LOCKED", "TRACKING")]
        self.assertEqual(acquired[0][1], 106)
        self.assertEqual(acquired[-1][1], 106)

    def test_stop_on_second_independent_weak_hit_and_reacquire_selected_id(self):
        bench = Bench(ticks=62)
        bench.visible = lambda b: (b.tick < 30 and b.pan == 106) or (b.tick >= 30 and b.pan == 90)
        bench.go("follow my pencil case")
        locks = [s for s in bench.samples if s[2] in ("LOCKED", "TRACKING")]
        self.assertEqual(locks[0][1], 106)
        first = locks[0]
        first_evidence = [p for p in bench.proposals if p[2] and p[0] <= first[0]]
        self.assertEqual(len(first_evidence), 2)
        self.assertNotEqual(first_evidence[0][0], first_evidence[1][0])
        self.assertFalse(any(first[0] <= tick < 30 for tick, _, _ in bench.moves))
        recovery = [s for s in locks if s[0] > 30 and s[1] == 90]
        self.assertTrue(recovery)
        self.assertEqual(recovery[0][3], first[3])
        self.assertTrue(any(s[2] == "LOST" and s[4] is None for s in bench.samples))
        self.assertTrue(any(proposal[3] for proposal in bench.proposals))
        self.assertEqual({tilt for _, _, tilt in bench.moves}, {90})
        self.assertTrue(all(90 <= pan <= 148 for _, pan, _ in bench.moves))
        pans = [90] + [p for _, p, _ in bench.moves]
        self.assertTrue(all(abs(a - b) <= 2 for a, b in pairwise(pans)))

    def test_one_weak_detection_alone_cannot_lock_even_with_optical_flow(self):
        bench = Bench(port=False, ticks=18)
        bench.visible = lambda b: True
        bench.score = lambda b: 0.48 if b.tick == 2 else 0.0
        bench.go("find my pencil case")
        self.assertEqual(len([p for p in bench.proposals if p[2]]), 1)
        self.assertTrue(all(s[3] is None for s in bench.samples))

    def test_full_absent_range_stops_and_no_serial_visual_search(self):
        bench = Bench(ticks=100)
        bench.go("find my phone charger")
        self.assertEqual(list(dict.fromkeys(p[1] for p in bench.proposals)), [90, 106, 122, 138, 148])
        self.assertTrue(bench.runtime.survey_done)
        self.assertEqual(bench.runtime.stats["search_outcome"], "NOT FOUND")
        self.assertIn("desk range", bench.runtime.stats["answer"])
        self.assertFalse(bench.runtime.request.ready)
        self.assertIsNone(bench.runtime.tracker.locked_id)
        self.assertEqual(bench.moves[-1][1], 148)
        digital = Bench(port=False, ticks=20)
        digital.go("where are my eyeglasses?")
        self.assertEqual(digital.moves, [])
        self.assertTrue(set(range(10)).issubset({p[4] for p in digital.proposals}))
        self.assertEqual(digital.runtime.stats["search_outcome"], "NOT FOUND")
        self.assertIn("camera view", digital.runtime.stats["answer"])

    def test_pause_and_roi_suppress_sweep_and_clear_returns_idle(self):
        bench = Bench(ticks=60)
        bench.visible = lambda b: b.tick >= 35

        def controls(b):
            if b.tick in (8, 23):
                b.runtime.command("pause")
            elif b.tick == 35:
                b.runtime.command("roi", b.box)
            elif b.tick == 42:
                b.runtime.command("clear")

        bench.action = controls
        bench.go()
        self.assertFalse(any(8 <= tick < 23 for tick, _, _ in bench.moves))
        self.assertTrue(any(23 <= tick < 35 for tick, _, _ in bench.moves))
        self.assertFalse(any(tick >= 35 for tick, _, _ in bench.moves))
        self.assertTrue(any(s[2] == "LOCKED" for s in bench.samples if 35 <= s[0] < 42))
        self.assertTrue(all(s[2] == "IDLE" for s in bench.samples if s[0] >= 42))
        self.assertFalse(bench.runtime.request.ready)

    def test_new_loss_rearms_survey_after_an_earlier_completed_empty_pass(self):
        bench = Bench(ticks=150)
        # An item arrives after the empty sweep has parked, then leaves for another view.
        bench.visible = lambda b: (88 <= b.tick < 105 and b.pan == 148) or (
            b.tick >= 105 and b.pan == 138
        )
        bench.go("follow my pencil case")
        locked = [s for s in bench.samples if s[2] in ("LOCKED", "TRACKING")]
        self.assertEqual(locked[0][1], 148)
        self.assertEqual(locked[-1][1], 138)
        self.assertEqual(locked[0][3], locked[-1][3])


if __name__ == "__main__":
    unittest.main()
