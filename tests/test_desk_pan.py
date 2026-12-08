import unittest

from desk_pan import PAN_STOPS, DeskPan
from desk_presence import PresenceResult
from eye_logic import Detection


EMPTY = PresenceResult("not_seen", "No sighting")


def match_at(x):
    item = Detection("mouse", .85, (x-20, 120, x+20, 160))
    return PresenceResult("detected", "Mouse", item)


class DeskPanTests(unittest.TestCase):
    def test_search_stops_and_uses_fresh_views_at_every_pose(self):
        head, now = 90, 0.
        control = DeskPan(head, now)
        locations, samples, commands = [], [], []
        for tick in range(1000):
            now = tick / 10
            action = control.tick(head, now)
            if action.pan is not None:
                self.assertLessEqual(abs(action.pan - head), 2)
                self.assertFalse(control.should_observe)
                head = action.pan
                commands.append(head)
            if action.reset:
                locations.append(head)
                samples.append(0)
            if control.should_observe:
                samples[-1] += 1
                self.assertIsNone(control.observe(head, EMPTY, 640, now).pan)
            if control.phase == "finished":
                break
        self.assertEqual(locations, list(PAN_STOPS))
        self.assertEqual(samples, [6]*len(PAN_STOPS))
        self.assertEqual(control.reason, "range_searched")
        self.assertTrue(all(90 <= pan <= 148 for pan in commands))
        self.assertIsNone(control.tick(head, now+100).pan)
        self.assertFalse(control.should_observe)

    def test_real_feedback_sign_and_dwell(self):
        control = DeskPan(112, 0)
        control.tick(112, .3)
        self.assertEqual(control.observe(112, match_at(290), 640, .3).pan, 113)
        self.assertFalse(control.should_observe)
        control.tick(113, .65)
        self.assertEqual(control.observe(113, match_at(385), 640, .65).pan, 111)
        for t in (1., 1.25, 1.5):
            control.tick(111, t)
            result = control.observe(111, match_at(640), 1280, t)
            self.assertIsNone(result.pan)
            self.assertEqual(result.phase, "centered" if t == 1.5 else "tracking")
        self.assertEqual(control.observe(111, EMPTY, 640, 2.).phase, "tracking")

    def test_one_loss_pause_and_one_reacquisition(self):
        control = DeskPan(100, 0)
        control.tick(100, .4)
        control.observe(100, match_at(320), 640, .4)
        for t in (1, 1.5, 2, 2.5, 3, 3.5, 4):
            self.assertEqual(control.observe(100, EMPTY, 640, t).phase, "tracking")
        self.assertEqual(control.observe(100, EMPTY, 640, 4.5).phase, "settling")
        self.assertTrue(control.tick(100, 4.9).reset)
        control.observe(100, match_at(320), 640, 5)
        for t in (6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5):
            result = control.observe(100, EMPTY, 640, t)
            self.assertIsNone(result.pan)
        self.assertEqual(control.reason, "target_lost_again")

    def test_exhausted_reacquisition_parks_at_best_verified_pose_and_stays_there(self):
        control = DeskPan(138, 0)
        control.tick(138, .3)
        self.assertEqual(control.observe(138, match_at(200), 640, .3).pan, 140)
        control.tick(140, .7)
        self.assertEqual(control.observe(140, match_at(260), 640, .7).pan, 142)
        # A worse image at 142° is a verified sighting but should not be the parking angle.
        control.tick(142, 1.)
        self.assertEqual(control.observe(142, match_at(248), 640, 1.).pan, 144)
        head = 144
        parked_moves = []
        for tick in range(14, 900):
            now = tick / 10
            returning = control.returning_to_view
            result = control.tick(head, now)
            if result.pan is not None:
                self.assertLessEqual(abs(result.pan - head), 2)
                head = result.pan
                if returning:
                    parked_moves.append(head)
            if control.should_observe:
                self.assertFalse(control.returning_to_view)
                control.observe(head, EMPTY, 640, now)
            if control.phase == "finished":
                self.assertTrue(result.reset)
                break
        self.assertEqual(control.reason, "last_confirmed_view")
        self.assertEqual(parked_moves, list(range(92, 141, 2)))
        self.assertEqual(head, 140)
        self.assertFalse(control.should_observe)
        self.assertIsNone(control.tick(head, now+80).pan)

    def test_flicker_ends_hold_and_resets_loss_clock(self):
        control = DeskPan(120, 0)
        control.tick(120, .3)
        control.observe(120, match_at(320), 640, .3)
        for i in range(15):
            self.assertEqual(control.observe(120, EMPTY, 640, 1+i*.1).phase, "tracking")
        control.observe(120, match_at(320), 640, 2.7)
        for i in range(7):
            self.assertEqual(control.observe(120, EMPTY, 640, 4+i).phase, "tracking")

    def test_park_timeout_prevents_unbounded_return(self):
        control = DeskPan(120, 0)
        control.tick(120, .3)
        self.assertEqual(control.observe(120, match_at(200), 640, .3).pan, 122)
        for i in range(8):
            control.tick(122, 1+.5*i)
            control.observe(122, EMPTY, 640, 1+.5*i)
        control.tick(122, 76)
        self.assertTrue(control.returning_to_view)
        self.assertIsNone(control.tick(122, 87).pan)
        self.assertEqual(control.reason, "park_timeout")

    def test_static_image_limit_and_clock(self):
        control = DeskPan(100, 0)
        head = 100
        for t in range(1, 10):
            control.tick(head, t)
            result = control.observe(head, match_at(100), 640, t)
            if result.pan is not None:
                head = result.pan
        self.assertEqual(head, 112)
        self.assertEqual(control.reason, "no_image_response")
        control = DeskPan(148, 0)
        control.tick(148, .3)
        self.assertIsNone(control.observe(148, match_at(100), 640, .4).pan)
        self.assertEqual(control.reason, "pan_limit")
        control = DeskPan(100, 0)
        control.tick(100, 1)
        self.assertIsNone(control.observe(100, match_at(100), 640, 80).pan)
        self.assertEqual(control.reason, "search_timeout")


if __name__ == "__main__":
    unittest.main()
