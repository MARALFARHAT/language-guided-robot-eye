import unittest
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np

from eye_logic import Detection
from operator_runtime import CameraBuffer, Frame, OperatorRuntime, Request


def until(predicate):
    deadline = monotonic() + 3
    while monotonic() < deadline:
        if predicate():
            return True
        sleep(0.01)
    return False


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.runtime = OperatorRuntime(1)
        self.image = np.random.default_rng(24).integers(0, 255, (120, 200, 3), dtype=np.uint8)

    def test_camera_startup_failure_ends_find_without_a_false_absence(self):
        run = self.runtime
        now = monotonic()
        run._command("submit", "find the banana", None)
        run._publish(None, now + 100, False)
        self.assertEqual(run.stats["state"], "INCOMPLETE")
        self.assertIn("camera", run.stats["answer"])
        self.assertFalse(run.request.ready)
        self.assertFalse(run.motor_attempted)

    def test_loss_preserves_the_selected_instance(self):
        run = self.runtime
        now = monotonic()
        frame = Frame(1, now, self.image)
        run._command("submit", "follow my mouse", frame)
        run.tracker.update(self.image, [Detection("mouse", 0.75, (20, 20, 60, 60))], now)
        run._publish(frame, now, True)
        ident = run.tracker.locked_id
        self.assertEqual(run.stats["state"], "LOCKED")
        run.tracker.update(np.zeros_like(self.image), [], now + 0.05)
        run._publish(frame, now + 0.05, True)
        self.assertEqual((run.stats["state"], run.stats["box"]), ("LOST", None))
        run._publish(Frame(2, now + 1, self.image), now + 1, True)
        self.assertEqual((run.stats["state"], run.stats["target_id"]), ("SEARCHING", ident))
        run._command("clear", None, frame)
        self.assertIsNone(run.tracker.locked_id)
        self.assertEqual(run.state, "IDLE")

    def test_click_selects_second_instance_and_region_works_while_idle(self):
        run = self.runtime
        now = monotonic()
        frame = Frame(1, now, self.image)
        run._command("find", "pen", frame)
        tracks = run.tracker.update(
            self.image,
            [Detection("pen", 0.9, (5, 10, 60, 45)), Detection("pen", 0.8, (120, 60, 186, 109))],
            now,
        )
        run._publish(frame, now, True)
        run._command("select_id", tracks[1].id, frame)
        self.assertEqual(run.tracker.locked_id, tracks[1].id)
        run._command("clear", None, frame)
        run._command("roi", (30, 20, 70, 65), frame)
        run._publish(frame, now, True)
        self.assertTrue(run.roi_only)
        self.assertEqual(run.stats["state"], "LOCKED")
        self.assertIsNone(run.stats["confidence"])
        self.assertFalse(run.request.ready)

    def test_slow_inference_does_not_block_frames_or_leak_an_old_query(self):
        from threading import Event

        started, release = Event(), Event()

        class Engine:
            backend, fallback_reason = "test", ""

            def detect(self, frame, phrase, scan_index=None, recovery=False):
                if phrase == "old":
                    started.set()
                    release.wait(1)
                return [Detection(phrase, 0.9, (2, 2, 16, 16))]

        run = self.runtime
        now = monotonic()
        run.frames.put(self.image, now)
        run.request = Request(1, "old", None, True)
        with patch("operator_runtime.OpenVision", return_value=Engine()):
            thread = Thread(target=run._infer)
            thread.start()
            try:
                self.assertTrue(started.wait(1))
                with run.guard:
                    run.request = Request(2, "new", 1, True)
                run.frames.put(self.image, now + 0.1)
                self.assertEqual(run.snapshot()[0].seq, 2)
                release.set()
                self.assertTrue(until(lambda: run.latest_result is not None))
                self.assertEqual(run.latest_result[0].phrase, "new")
                self.assertEqual(run.latest_result[1].seq, 2)
            finally:
                run.stop.set()
                thread.join(1)

    def test_history_is_bounded_and_in_temporal_order(self):
        hub = CameraBuffer()
        for index in range(50):
            hub.put(np.array([index]), index * 0.125)
        self.assertEqual(len(hub.history), 16)
        steps = [int(im[0]) for im in hub.between(1, 50)]
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(len(steps), 3)
        self.assertEqual(hub.read()[1], 8.0)
