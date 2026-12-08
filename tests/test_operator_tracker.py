"""Image-space regression checks on rendered objects with known identities."""

import unittest

import cv2
import numpy as np

from eye_logic import Detection, intersection_over_union
from operator_tracker import ObjectTracker, reproject_detections


RED = (38, 54, 211)
BLUE = (185, 88, 32)


def box_at(x, y):
    return (x, y, x + 48, y + 36)


def desk(*objects):
    frame = np.full((200, 360, 3), 135, np.uint8)
    texture = np.random.default_rng(7).integers(-7, 8, size=frame.shape, dtype=np.int16)
    frame = (frame + texture).astype(np.uint8)
    for box, color in objects:
        x, y, u, v = box
        frame[y:v, x:u] = color
        cv2.ellipse(frame, (x + 14, y + 11), (6, 4), 0, 0, 360, (32, 30, 41), -1)
        for dx, dy in [(29, 9), (35, 16), (12, 24), (30, 25)]:
            cv2.rectangle(frame, (x + dx, y + dy), (x + dx + 3, y + dy + 3), (215, 211, 202), -1)
    return frame


def item(box, conf=0.86, label="mouse"):
    return Detection(label, conf, box)


class InstanceTrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = ObjectTracker()

    def test_click_id_is_stable_when_two_instances_change_places_after_pickup(self):
        left, right = box_at(30, 30), box_at(230, 48)
        objects = self.tracker.update(desk((left, RED), (right, BLUE)), [item(left), item(right)], 0.0)
        red, blue = objects
        self.assertTrue(self.tracker.lock(blue.id))
        self.assertEqual(self.tracker.update(desk(), [], 0.3), [])
        self.assertFalse(self.tracker.lock(red.id))
        red_new, blue_new = box_at(236, 40), box_at(28, 88)
        returned = self.tracker.update(
            desk((blue_new, BLUE), (red_new, RED)), [item(blue_new), item(red_new)], 1.0
        )
        by_id = {v.id: v for v in returned}
        self.assertEqual(set(by_id), {red.id, blue.id})
        self.assertEqual(by_id[red.id].box, red_new)
        self.assertEqual(by_id[self.tracker.locked_id].box, blue_new)
        self.assertGreater(len(by_id[blue.id].trail), 1)

    def test_no_identity_claim_for_indistinguishable_returns(self):
        first, second = box_at(28, 60), box_at(260, 60)
        tracks = self.tracker.update(
            desk((first, RED), (second, RED)), [item(first), item(second)], 0.0
        )
        self.tracker.lock(tracks[0].id)
        self.assertEqual(self.tracker.follow_frame(desk(), 0.2), [])
        middle = box_at(145, 60)
        found = self.tracker.update(desk((middle, RED)), [item(middle)], 0.8)
        self.assertEqual(len(found), 1)
        self.assertNotIn(found[0].id, [v.id for v in tracks])
        self.assertEqual(self.tracker.get(self.tracker.locked_id).last_seen, 0.0)

    def test_flow_tracks_motion_and_stops_on_occlusion(self):
        first, second = box_at(50, 32), box_at(57, 41)
        start = self.tracker.update(desk((first, BLUE)), [item(first)], 5.0)[0]
        moved = self.tracker.follow_frame(desk((second, BLUE)), 5.10)[0]
        self.assertEqual(moved.id, start.id)
        self.assertEqual(moved.source, "flow")
        self.assertGreater(intersection_over_union(moved.box, second), 0.84)
        self.assertGreater(moved.velocity[0], 0)
        self.assertGreater(moved.velocity[1], 0)
        self.assertEqual(moved.last_detected, 5.0)
        self.assertEqual(moved.last_seen, 5.1)
        self.assertEqual(self.tracker.update(desk(), [], 5.2), [])
        self.assertEqual(self.tracker.get(start.id).last_seen, 5.1)

    def test_slow_detector_allows_fresh_visual_evidence_until_timeout(self):
        a = box_at(50, 30)
        frame = desk((a, BLUE))
        self.tracker.set_detector_interval(3.)
        first = self.tracker.update(frame, [item(a)], 0.)[0]
        for stamp in (.3, .8, 1.4, 2.1, 3.7):
            track = self.tracker.follow_frame(frame, stamp)[0]
            self.assertEqual((track.id, track.last_detected), (first.id, 0.))
            self.assertEqual(track.last_seen, stamp)
        self.assertEqual(self.tracker.follow_frame(desk(), 3.8), [])
        self.tracker.set_detector_interval(60.)
        self.assertLessEqual(self.tracker.flow_horizon, 8.)

    def test_partial_obstruction_and_rotation_keep_detector_id(self):
        box = box_at(110, 100)
        frame = desk((box, BLUE))
        first = self.tracker.update(frame, [item(box)], 0.0)[0]
        transform = cv2.getRotationMatrix2D((134, 118), 18.0, 1.0)
        rotated = cv2.warpAffine(frame, transform, (360, 200), borderMode=cv2.BORDER_REPLICATE)
        cv2.rectangle(rotated, (109, 98), (118, 134), (30, 30, 30), -1)
        rotated_box = (105, 94, 165, 142)
        self.assertEqual(self.tracker.update(rotated, [item(rotated_box)], 0.1)[0].id, first.id)

    def test_high_then_low_and_stale_result(self):
        a, b = box_at(30, 30), box_at(190, 50)
        frame = desk((a, BLUE), (b, RED))
        self.assertEqual(self.tracker.update(frame, [item(a, 0.18)], 0.1), [])
        first = self.tracker.update(frame, [item(a)], 0.2)[0]
        lighter = self.tracker.update(frame, [item(b, 0.18), item(a, 0.18)], 0.4)
        self.assertEqual([v.id for v in lighter], [first.id])
        self.assertAlmostEqual(lighter[0].confidence, 0.18)
        self.assertEqual(self.tracker.update(desk(), [], 0.3), lighter)
        self.assertEqual(self.tracker.follow_frame(frame, 2.0), [])

    def test_receiving_new_query_and_expired_identity(self):
        a = box_at(30, 30)
        frame = desk((a, BLUE))
        b = box_at(160, 50)
        first, stray = self.tracker.update(desk((a, BLUE), (b, RED)), [item(a), item(b)], 0.0)
        self.tracker.lock(first.id)
        self.tracker.update(desk(), [], 8.2)
        self.assertEqual(self.tracker.get(first.id).last_seen, 0.0)
        self.assertIsNone(self.tracker.get(stray.id))
        other = self.tracker.update(frame, [item(a)], 9.0)[0]
        self.assertEqual(other.id, first.id)
        self.tracker.reset()
        self.assertIsNone(self.tracker.locked_id)
        self.assertEqual(self.tracker.visible, [])
        different = self.tracker.update(frame, [item(a, label="doll")], 10.0)[0]
        self.assertNotIn(different.id, [first.id, other.id])

    def test_manual_selection_and_recognition_recovery(self):
        a, b = box_at(70, 42), box_at(210, 90)
        initial = desk((a, RED))
        ident = self.tracker.lock_roi(initial, a, 0.0)
        self.assertIsNone(self.tracker.get(ident).last_detected)
        self.assertEqual(self.tracker.follow_frame(desk(), 0.1), [])
        recovered = self.tracker.follow_frame(desk((b, RED)), 0.5)[0]
        self.assertEqual(recovered.id, ident)
        self.assertEqual(recovered.box, b)
        self.assertIsNone(recovered.last_detected)
        self.assertEqual(self.tracker.update(desk((b, RED)), [item(b)], 0.6)[0].id, ident)
        self.assertEqual(self.tracker.get(ident).label, "mouse")
        self.assertEqual(self.tracker.lock_roi(desk((b, RED)), b, 0.6), ident)

    def test_long_detector_latency_is_warped_or_dropped(self):
        a, b, c = box_at(72, 35), box_at(80, 42), box_at(90, 52)
        initial, mid, last = [desk((box, BLUE)) for box in (a, b, c)]
        projected = reproject_detections(initial, last, [item(a)], intermediate=[mid])
        self.assertEqual(len(projected), 1)
        self.assertGreater(intersection_over_union(projected[0].box, c), 0.80)
        self.assertEqual(reproject_detections(initial, desk(), [item(a)]), [])

    def test_delayed_roi_is_projected_to_the_displayed_objects_current_position(self):
        a, b = box_at(42, 32), box_at(56, 42)
        first, second = desk((a, BLUE)), desk((b, BLUE))
        self.tracker.follow_frame(first, 1.0)
        self.tracker.follow_frame(second, 1.3)
        ident = self.tracker.lock_roi(first, a, 1.0)
        tr = self.tracker.get(ident)
        self.assertEqual(tr.last_seen, 1.3)
        self.assertGreater(intersection_over_union(tr.box, b), 0.82)

    def test_rejected_bad_boxes_and_manual_roi(self):
        frame = desk()
        self.assertEqual(
            self.tracker.update(frame, [item((0, 0, 1, 1)), item((0, 0, np.nan, 28))], 0.0), []
        )
        with self.assertRaises(ValueError):
            self.tracker.lock_roi(frame, (-8, -4, -2, 0), 0.1)


if __name__ == "__main__":
    unittest.main()
