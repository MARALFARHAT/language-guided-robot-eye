import unittest

import cv2

from eye_logic import Detection, intersection_over_union
from operator_tracker import ObjectTracker
from verify_pen_motion import BENCH_FRAME, frames


@unittest.skipUnless(BENCH_FRAME.is_file(), "requires the packaged C270 bench frame")
class PhotographedPenTests(unittest.TestCase):
    def test_selected_pen_can_return_rotated_without_claiming_an_empty_box(self):
        source = cv2.imread(str(BENCH_FRAME))
        for angle in (12, 25, 45, 65, 85):
            seq = list(frames(source, return_pose=(angle, -50, -280)))
            returned, truth, _ = seq[-1]
            hidden = seq[-2][0]
            for candidate, same_pen in [(returned, True), (hidden, False)]:
                with self.subTest(angle=angle, same_pen=same_pen):
                    tracker = ObjectTracker()
                    reference = Detection("pen", 0.56, (325, 608, 1008, 686))
                    first = tracker.update(source, [reference], 0.0)[0]
                    tracker.lock(first.id)
                    self.assertEqual(tracker.follow_frame(hidden, 1.0), [])
                    next_box = Detection("pen", 0.6, truth)
                    views = tracker.update(candidate, [next_box], 11.0)
                    self.assertEqual(len(views), 1)
                    self.assertEqual(views[0].id == first.id, same_pen)

    def test_surviving_background_features_cannot_hold_the_missing_pen(self):
        sequence = frames(cv2.imread(str(BENCH_FRAME)))
        image, _, _ = next(sequence)
        tracker = ObjectTracker()
        # Native-frame box and confidence from the first recorded C270 lock.
        first = tracker.update(image, [Detection("pen", 0.56, (325, 608, 1008, 686))], 0.0)[0]
        tracker.lock(first.id)
        for index, (frame, truth, visibility) in enumerate(sequence, 1):
            if visibility == "returned":
                break  # Live model reacquisition is checked by verify_pen_motion.py.
            visible = tracker.follow_frame(frame, index / 7.0)
            with self.subTest(frame=index, visibility=visibility):
                if visibility == "hidden":
                    self.assertEqual(visible, [])
                else:
                    self.assertEqual([v.id for v in visible], [first.id])
                    self.assertGreater(intersection_over_union(visible[0].box, truth), 0.7)
