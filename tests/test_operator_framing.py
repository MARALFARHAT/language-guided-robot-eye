import unittest

from operator_framing import centered_in_view, follow_crop


class FollowFramingTests(unittest.TestCase):
    def test_vertical_framing_leaves_horizontal_pan_error_visible(self):
        centered = (560, 540, 720, 660)
        shape = (960, 1280, 3)
        crop = follow_crop(shape, centered)
        self.assertEqual(crop, (0, 312, 1280, 888))
        self.assertTrue(centered_in_view(centered, crop))
        right = (960, 540, 1120, 660)
        self.assertEqual(follow_crop(shape, right), crop)
        self.assertFalse(centered_in_view(right, crop))

    def test_keep_large_target_and_reject_unattainable_center(self):
        shape = (960, 1280, 3)
        for box in ((230, 5, 1090, 880), (560, 24, 720, 120), (560, 845, 720, 959)):
            crop = follow_crop(shape, box)
            self.assertLessEqual(crop[1], box[1])
            self.assertGreaterEqual(crop[3], box[3])
            self.assertGreaterEqual(crop[1], 0)
            self.assertLessEqual(crop[3], shape[0])
        self.assertFalse(centered_in_view(box, crop))
        self.assertEqual(follow_crop(shape, (5, 0, 20, 959)), (0, 0, 1280, 960))
        self.assertEqual(follow_crop(shape, None), (0, 0, 1280, 960))
        self.assertFalse(centered_in_view(None, crop))

    def test_native_low_pencil_case_and_upper_hand_can_still_be_centered(self):
        shape = (960, 1280, 3)
        for box, expected in (((457, 722, 782, 864), (0, 626, 1280, 960)),
                              ((544, 78, 730, 238), (0, 0, 1280, 316))):
            crop = follow_crop(shape, box)
            self.assertEqual(crop, expected)
            self.assertTrue(centered_in_view(box, crop))
        clipped_hand = (570, 0, 720, 65)
        crop = follow_crop(shape, clipped_hand)
        self.assertFalse(centered_in_view(clipped_hand, crop))
