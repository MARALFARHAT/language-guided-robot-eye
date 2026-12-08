import csv
import io
import itertools
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import robot_eye as app
from eye_head import Head
from eye_logic import Detection


FRAME_SHAPE = (480, 640, 3)
CENTER_CUP = Detection("cup", 0.94, (260, 190, 380, 290))
RIGHT_CUP = Detection("cup", 0.91, (285, 190, 405, 290))


def new_trial():
    return app.Trial("drink", ("cup",), "cup", "keywords", 0.0, "2026-12-06T00:00:00+00:00", 90, 90)


class ApplicationTests(unittest.TestCase):
    def test_full_height_camera_uses_actual_returned_shape_and_falls_back_to_720p(self):
        for native_height, expected_height in ((960, 960), (480, 720)):
            with self.subTest(native_height=native_height):
                cv2 = Mock()
                camera = cv2.VideoCapture.return_value
                first = SimpleNamespace(shape=(native_height, 1280, 3), size=1)
                fallback = SimpleNamespace(shape=(720, 1280, 3), size=1)
                camera.read.side_effect = [(True, first)] * 3 + [(True, fallback)]
                cap, frame = app.open_camera(cv2, 1, full=True)
                self.assertIs(cap, camera)
                self.assertEqual(frame.shape[0], expected_height)
                heights = [c.args[1] for c in camera.set.call_args_list
                           if c.args[0] == cv2.CAP_PROP_FRAME_HEIGHT]
                self.assertEqual(heights, [960] if native_height == 960 else [960, 720])

    def test_pan_only_moves_pan_and_requires_two_axis_lock_without_nodding(self):
        trial = new_trial()
        head = Head()
        below_right = Detection("cup", 0.94, (300, 225, 420, 325))
        below_center = Detection("cup", 0.94, (260, 225, 380, 325))
        with patch.object(head, "gesture") as gesture, patch.object(app, "KP_PAN", 0.05):
            trial.update([below_right], FRAME_SHAPE, 0.0, head, pan_only=True)
            self.assertEqual(head.pan, 90 + 2 * app.PAN_SIGN)  # 40 pixels right of center
            self.assertEqual(head.tilt, 90)
            for now in (0.2, 0.5, 0.8):
                trial.update([below_center], FRAME_SHAPE, now, head, pan_only=True)
            self.assertIsNone(trial.lock_s)
            for now in (1.0, 1.3, 1.6):
                trial.update([CENTER_CUP], FRAME_SHAPE, now, head, pan_only=True)
            self.assertEqual(trial.lock_s, 1.6)
            self.assertEqual(head.tilt, 90)
            gesture.assert_not_called()

    def test_lock_requires_dwell_and_consecutive_frames_after_a_loss(self):
        trial = new_trial()
        head = Head()
        with patch.object(head, "gesture", wraps=head.gesture) as gesture:
            for now in (0.0, 0.2):
                trial.update([CENTER_CUP], FRAME_SHAPE, now, head)
            for now in (0.3, 0.4):
                self.assertIsNone(trial.update([], FRAME_SHAPE, now, head))
            self.assertEqual(trial.losses, 1)
            self.assertEqual(trial.centered_frames, 0)
            self.assertIsNone(trial.centered_since)
            for now in (0.6, 1.1):
                trial.update([CENTER_CUP], FRAME_SHAPE, now, head)
            self.assertIsNone(trial.lock_s, "Dwell elapsed, but only two frames were consecutive.")
            gesture.assert_not_called()
            trial.update([CENTER_CUP], FRAME_SHAPE, 1.2, head)
            self.assertEqual(trial.lock_s, 1.2)
            self.assertIsNone(trial.distance_mm)
            self.assertEqual((trial.frames, trial.matched_frames), (7, 5))
            gesture.assert_called_once_with("N")

    def test_tracking_and_control_resume_after_first_lock_without_another_nod(self):
        trial = new_trial()
        head = Head()
        with (patch.object(head, "gesture", wraps=head.gesture) as gesture,
              patch.object(head, "distance_mm", wraps=head.distance_mm) as distance,
              patch.object(app, "KP_PAN", 0.04)):
            for now in (0.0, 0.1, 0.2):
                trial.update([CENTER_CUP], FRAME_SHAPE, now, head)
            self.assertIsNone(trial.lock_s, "Enough frames arrived, but dwell was too short.")
            trial.update([CENTER_CUP], FRAME_SHAPE, 0.5, head)
            self.assertEqual(trial.lock_s, 0.5)
            self.assertEqual(trial.update([RIGHT_CUP], FRAME_SHAPE, 2.0, head), RIGHT_CUP)
            self.assertEqual(head.pan, 90 + app.PAN_SIGN)  # 25 pixels right of center
            self.assertEqual(head.tilt, 90)
            for now in (2.1, 2.2):
                trial.update([], FRAME_SHAPE, now, head)
            for now in (2.3, 2.6, 2.9):
                trial.update([CENTER_CUP], FRAME_SHAPE, now, head)
            self.assertEqual((trial.frames, trial.matched_frames, trial.losses), (10, 8, 1))
            self.assertEqual(trial.lock_s, 0.5)
            gesture.assert_called_once_with("N")
            distance.assert_called_once_with()

    def test_keyboard_intent_detects_selects_and_writes_one_csv_row_on_quit(self):
        keys = [*map(ord, "idrink"), 13, -1, -1, ord("q")]
        cv2 = Mock()
        cv2.waitKey.side_effect = keys
        cv2.getWindowProperty.return_value = 1
        frame = SimpleNamespace(shape=FRAME_SHAPE, size=480 * 640 * 3)
        camera = Mock()
        camera.read.return_value = True, frame
        model = Mock()
        model.names = {0: "person", 41: "cup"}
        boxes = Mock()
        boxes.xyxy.tolist.return_value = [list(CENTER_CUP.box)]
        boxes.conf.tolist.return_value = [CENTER_CUP.confidence]
        boxes.cls.tolist.return_value = [41.0]
        model.predict.return_value = [SimpleNamespace(boxes=boxes, names=model.names)]
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory, "trials_log.csv")
            args = app.parse_args(["--dry-run", "--no-llm", "--log", str(log)])
            with (patch.object(app.time, "monotonic", side_effect=itertools.count(1.0, 0.25)),
                  redirect_stdout(io.StringIO())):
                count = app.camera_loop(cv2, camera, frame, model, args, Head())
            with log.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual(count, len(keys))
        self.assertEqual(cv2.imshow.call_count, count)
        self.assertEqual(model.predict.call_count, count)
        self.assertEqual(model.predict.call_args.kwargs["classes"], [41])
        self.assertEqual(len(rows), 1)
        expected = {
            "intent": "drink", "seen": "cup", "choice": "cup", "selector": "keywords",
            "dry_run": "1", "locked": "1", "distance_mm": "", "end_reason": "quit",
            "tracking_frames": "3", "matched_frames": "3", "loss_events": "0",
        }
        self.assertEqual({key: rows[0][key] for key in expected}, expected)
        self.assertAlmostEqual(float(rows[0]["seconds_to_lock"]), 0.75)

    def test_cli_requires_exactly_one_connection_mode(self):
        for argv in ([], ["--camera", "0"], ["--dry-run", "--port", "COM5"]):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                app.parse_args(argv)
            self.assertEqual(error.exception.code, 2)
        self.assertTrue(app.parse_args(["--dry-run"]).dry_run)
        self.assertEqual(app.parse_args(["--port", "COM5"]).port, "COM5")

    def test_look_for_selects_yoloe_and_preserves_first_prompt_order(self):
        args = app.parse_args(["--dry-run", "--look-for", "Binder   Clip", "eraser", "binder clip"])
        self.assertEqual(args.detector, "yoloe")
        self.assertEqual(args.look_for, ["binder clip", "eraser"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            app.parse_args(["--dry-run", "--detector", "tabletop", "--look-for", "binder clip"])
        self.assertEqual(error.exception.code, 2)

    def test_stationery_preset_supplies_distinct_labels_and_rejects_conflicting_flags(self):
        args = app.parse_args(["--dry-run", "--stationery"])
        self.assertEqual(args.detector, "yoloe")
        self.assertEqual(args.look_for, list(app.STATIONERY_LABELS))
        self.assertTrue({"pen", "pencil", "pencil case", "black pouch"} <= set(args.look_for))
        for other in (["--look-for", "cup"], ["--detector", "tabletop"]):
            with self.subTest(other=other), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                app.parse_args(["--dry-run", "--stationery", *other])

    def test_where_question_follows_box_and_clears_location_if_target_disappears(self):
        args = app.parse_args(["--dry-run", "--stationery", "--no-llm", "--intent", "Where is the pencil case?"])
        cv2, camera = Mock(), Mock()
        cv2.waitKey.side_effect = [-1, -1, ord("q")]
        cv2.getWindowProperty.return_value = 1
        frame = SimpleNamespace(shape=FRAME_SHAPE, size=640 * 480 * 3)
        camera.read.return_value = True, frame
        model = SimpleNamespace(names={0: "pencil case"})
        boxes = [[Detection("pencil case", .8, (100, 30, 260, 150))],
                 [Detection("pencil case", .8, (140, 30, 300, 150))], []]
        with (patch.object(app, "detect", side_effect=boxes), patch.object(app, "write_trial"),
              patch.object(app, "draw") as draw, redirect_stdout(io.StringIO())):
            app.camera_loop(cv2, camera, frame, model, args, Head())

        lines = [call.args[4] for call in draw.call_args_list]
        self.assertIn("pencil case: upper left of camera view", lines[0])
        self.assertIn("pencil case: upper middle of camera view", lines[1])
        self.assertFalse(any("of camera view" in line for line in lines[2]))
        self.assertIn("waiting", lines[2][1])

    def test_pouch_clue_follows_only_current_frames_and_never_drives_or_matches(self):
        args = app.parse_args(["--port", "COM6", "--stationery", "--intent", "Where is the pencil case?"])
        head = Mock(is_dry_run=False, pan=90, tilt=90)
        cv2, camera = Mock(), Mock()
        cv2.waitKey.side_effect = [-1, -1, ord("q")]
        cv2.getWindowProperty.return_value = 1
        frame = SimpleNamespace(shape=FRAME_SHAPE, size=640 * 480 * 3)
        camera.read.return_value = True, frame
        model = SimpleNamespace(names={0: "pencil case", 1: "black pouch"})
        frames = [[Detection("black pouch", .71, (450, 200, 560, 270))],
                  [Detection("black pouch", .74, (350, 200, 440, 270))], []]
        with (patch.object(app, "detect", side_effect=frames), patch.object(app, "draw") as draw,
              patch.object(app, "write_trial") as save, redirect_stdout(io.StringIO())):
            app.camera_loop(cv2, camera, frame, model, args, head)

        self.assertEqual(head.method_calls, [])
        self.assertTrue(all(call.args[3] is None for call in draw.call_args_list))
        lines = [call.args[4] for call in draw.call_args_list]
        self.assertIn("Possible case: black pouch, middle right (unconfirmed)", lines[0])
        self.assertIn("Possible case: black pouch, center (unconfirmed)", lines[1])
        self.assertFalse(any("Possible case" in line for line in lines[2]))
        save.assert_called_once()
        self.assertIsNone(save.call_args.args[1].target)
        self.assertEqual(save.call_args.args[-1], "no_match")

    def test_open_vocabulary_hardware_view_only_identifies_without_servo_commands(self):
        head = Mock(is_dry_run=False, pan=90, tilt=90)
        off_center = Detection("bus", 0.9, (292, 190, 412, 290))
        centered = Detection("bus", 0.9, CENTER_CUP.box)
        trial = app.start_trial("find the bus", [off_center], False, head, frozenset({"bus"}))
        self.assertEqual(trial.target, "bus")
        for index, detection in enumerate([off_center, centered, centered, centered]):
            match = trial.update([detection], FRAME_SHAPE, trial.started + index * 0.5, head)
            self.assertEqual(match, detection)
        self.assertEqual(trial.matched_frames, 4)
        self.assertIsNone(trial.lock_s)
        self.assertEqual(head.method_calls, [])

    def test_open_scene_selects_a_stapler_and_lists_only_objects_in_the_frame(self):
        args = app.parse_args(["--dry-run", "--detector", "yoloe", "--no-llm", "--intent", "find my stapler"])
        head = Head()
        cv2, camera, model = Mock(), Mock(), Mock()
        cv2.waitKey.side_effect = [ord("v"), ord("q")]
        cv2.getWindowProperty.return_value = 1
        frame = SimpleNamespace(shape=FRAME_SHAPE, size=640 * 480 * 3)
        camera.read.return_value = True, frame
        model.names = {4: "bus", 15: "stapler", 33: "suitcase"}
        boxes = Mock()
        boxes.cls.tolist.return_value = [4, 15]
        boxes.conf.tolist.return_value = [0.9, 0.8]
        boxes.xyxy.tolist.return_value = [CENTER_CUP.box, RIGHT_CUP.box]
        model.predict.return_value = [SimpleNamespace(boxes=boxes, names=model.names)]
        console = io.StringIO()
        with patch.object(app, "draw") as draw, patch.object(app, "write_trial") as save, redirect_stdout(console):
            app.camera_loop(cv2, camera, frame, model, args, head)

        detections, match = draw.call_args_list[0].args[2:4]
        self.assertEqual([item.label for item in detections], ["bus", "stapler"])
        self.assertEqual(match.label, "stapler")
        self.assertEqual(head.pan, 90 + app.PAN_SIGN)
        self.assertIsNone(model.predict.call_args.kwargs["classes"])
        self.assertIn("Visible: bus, stapler", console.getvalue().splitlines())
        self.assertEqual(draw.call_args_list[-1].args[4][1], "Visible: bus, stapler")
        self.assertEqual(save.call_args.args[1].target, "stapler")
