import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import desk_search as desk
from desk_presence import PresenceResult, parse_question
from eye_logic import Detection


class Scene:
    def __init__(self):
        self.clock = 0.
        self.frame_number = 0
        self.head = Mock(pan=90)
        self.moves = []
        self.head.angles.side_effect = self.move
        self.search = Mock()
        self.search.ask.side_effect = self.ask
        self.search.observe.side_effect = self.observe
        self.images = []
        self.ask("Where is the mouse?")
        self.behavior = lambda pan: None

    def ask(self, request):
        self.search.request = request
        self.search.target = parse_question(request)

    def move(self, pan, tilt):
        self.moves.append((self.frame_number, self.clock, pan, tilt))
        self.head.pan = pan

    def read(self):
        self.frame_number += 1
        self.clock += .31
        return True, SimpleNamespace(shape=(480, 640, 3), number=self.frame_number)

    def observe(self, frame):
        self.images.append((frame.number, self.clock, self.head.pan, self.search.tracker))
        if not self.search.target:
            return None
        center = self.behavior(self.head.pan)
        if center is None:
            return PresenceResult("not_seen", "No sighting")
        match = Detection("mouse", .8, (center-20, 150, center+20, 240))
        return PresenceResult("detected", "Mouse", match)


class MovingDeskTests(unittest.TestCase):
    def test_unsupported_powered_start_never_opens_port(self):
        scene = Scene()
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(port="TEST", log=Path(tmp)/"log.csv", intent="Find a whale")
            with (patch.object(desk, "DeskSearch", return_value=scene.search),
                  patch.object(desk, "Head") as head,
                  patch.object(desk.app, "open_camera") as camera,
                  self.assertRaises(ValueError)):
                desk.run(args)
            head.assert_not_called()
            camera.assert_not_called()

    def test_fresh_views_after_sweep_and_center_hold(self):
        scene = Scene()
        scene.behavior = lambda pan: 320 if pan == 106 else None
        with patch.object(desk.time, "monotonic", side_effect=lambda: scene.clock):
            moving = desk.MovingDesk(scene.head, scene.search)
            for _ in range(28):
                _, frame = scene.read()
                moving.observe(frame)
        self.assertEqual([m[2] for m in scene.moves], list(range(92, 107, 2)))
        self.assertEqual([i[2] for i in scene.images][:6], [90]*6)
        arrival = scene.moves[-1][1]
        new_views = [v for v in scene.images if v[2] == 106]
        self.assertGreaterEqual(new_views[0][1] - arrival, .26)
        self.assertTrue(all(v[2] in {90,106} for v in scene.images))
        self.assertIsNot(scene.images[0][3], new_views[0][3])
        self.assertGreaterEqual(len(new_views), 3)
        self.assertEqual(moving.control.phase, "centered")

    def test_normal_entry_pause_edit_and_unsupported_request_hold_the_head(self):
        scene = Scene()
        scene.behavior = lambda pan: 80
        camera = Mock()
        camera.read.side_effect = scene.read
        keys = [ord("p"), ord("i"), ord("x"), ord("y"), 13, ord("p"), -1, ord("3"), -1, -1, ord("q")]
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(port="TEST", log=Path(tmp)/"log.csv", intent="Where is the mouse?",
                                   camera=1, max_frames=None, record_search=None)
            with (patch.object(desk.time, "monotonic", side_effect=lambda: scene.clock),
                  patch.object(desk, "DeskSearch", return_value=scene.search),
                  patch.object(desk.app, "open_camera", return_value=(camera, None)),
                  patch.object(desk, "render"),
                  patch.object(desk, "cv2") as cv,
                  patch.object(desk, "Head", return_value=scene.head),
                  redirect_stdout(io.StringIO())):
                cv.waitKey.side_effect = keys
                cv.getWindowProperty.return_value = 1
                desk.run(args)
        frames = [move[0] for move in scene.moves]
        self.assertIn(1, frames)
        self.assertTrue(all(n == 1 or n > 8 for n in frames))
        self.assertTrue(any(n > 8 for n in frames))
        self.assertTrue(all(t == 90 for _, _, _, t in scene.moves))
        scene.head.light_off.assert_called_once()
        scene.head.close.assert_called_once()
        camera.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
