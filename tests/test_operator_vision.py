import os
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np

from eye_logic import Detection, intersection_over_union
from operator_vision import (
    OpenVision, acquire_candidates, neutral_surface, parse_prompt, prompt_phrases, scan_region, suppress_overlap,
)


class TestOperatorVision(unittest.TestCase):
    def test_free_text_and_instance_attributes(self):
        self.assertEqual(parse_prompt("Where is my wireless mouse?"), ("find", "wireless mouse"))
        self.assertEqual(parse_prompt("Track the BLACK pen"), ("track", "black pen"))
        self.assertEqual(parse_prompt("look for the brass pipe fitting"), ("find", "brass pipe fitting"))
        self.assertEqual(parse_prompt("find something I can write with"), ("find", "pen"))
        self.assertEqual(parse_prompt("find something I can drink from"), ("find", "cup"))
        self.assertEqual(parse_prompt("find the pencil"), ("find", "pencil"))
        self.assertEqual(prompt_phrases("striped ceramic teapot"), (("striped ceramic teapot",), ()))
        positives, rivals = prompt_phrases("black pen")
        self.assertEqual(positives, ("black pen", "black ballpoint pen"))
        self.assertIn("blue pen", rivals)
        with self.assertRaises(ValueError):
            parse_prompt("find ")

    def test_scan_regions_cover_each_scale(self):
        for group in (0, 5):
            covered = np.zeros((72, 128), bool)
            for n in range(group, group+5):
                x1, y1, x2, y2 = scan_region(128, 72, n)
                covered[y1:y2, x1:x2] = True
            self.assertTrue(covered.all())
        self.assertNotEqual(scan_region(128, 72, 0), scan_region(128, 72, 5))
        self.assertEqual(scan_region(128, 72, 0), scan_region(128, 72, 10))

    def test_crop_mapping_and_competing_labels(self):
        v = OpenVision.__new__(OpenVision)
        v._encode = Mock(return_value=("part. cable.", [range(1, 2), range(3, 4)], 1))
        v._forward = Mock(return_value=(
            np.array([[.65, .10], [.51, .64], [.72, .10]]),
            np.array([[.5, .5, .4, .2], [.6, .7, .1, .1], [.05, .5, .1, .15]]),
        ))
        frame = np.zeros((200, 400, 3), np.uint8)
        matches = v._region(frame, (100, 50, 300, 150), "part", .32)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].box, (160., 90., 240., 110.))

    def test_nms_keeps_separate_instances_and_highest_score(self):
        a = Detection("box", .44, (1, 2, 41, 42))
        b = Detection("box", .55, (3, 4, 43, 44))
        c = Detection("box", .57, (55, 3, 95, 43))
        self.assertEqual(suppress_overlap([a, b, c]), [c, b])

    def test_white_prompt_excludes_dark_object_on_light_desk(self):
        desk = np.full((60, 100, 3), 160, np.uint8)
        desk[10:45, 5:39] = (1, 2, 1)
        desk[10:45, 60:94] = (182, 119, 81)  # white surface under blue webcam lighting
        calibration = np.asarray([190, 158, 152])
        self.assertFalse(neutral_surface(desk, (5, 10, 39, 45), "white", calibration))
        self.assertTrue(neutral_surface(desk, (60, 10, 94, 45), "white", calibration))

    def test_small_zipper_detail_and_genuine_small_objects(self):
        white = "white computer mouse"
        patch = Detection(white, .29, (780, 404, 832, 447))  # live false lock, 52 x 43 px
        self.assertEqual(acquire_candidates([], [patch], 1280*720, True), [])
        strong = Detection(white, .57, patch.box)
        self.assertEqual(acquire_candidates([], [strong], 1280*720, True), [strong])
        a = Detection(white, .34, patch.box)
        b = Detection(white, .39, (781, 403, 833, 446))
        self.assertEqual(suppress_overlap(acquire_candidates([a], [b], 1280*720, True)), [b])

    def test_weak_proposal_requires_recovery_mode(self):
        v = OpenVision.__new__(OpenVision)
        weak = Detection("widget", .21, (4, 4, 44, 44))
        v._region = Mock(return_value=[weak])
        frame = np.zeros((100, 160, 3), np.uint8)
        self.assertEqual(v.detect(frame, "widget"), [])
        self.assertEqual(v.detect(frame, "widget", recovery=True), [weak])

    def test_full_frame_is_also_checked_while_scanning(self):
        v = OpenVision.__new__(OpenVision)
        v._region = Mock(return_value=[])
        frame = np.zeros((100, 200, 3), np.uint8)
        v.detect(frame, "find my glasses", scan_index=4)
        self.assertEqual(v._region.call_count, 2)
        self.assertEqual(v._region.call_args_list[0].args[1:3], ((0, 0, 200, 100), "glasses"))
        self.assertEqual(v._region.call_args_list[1].args[1], scan_region(200, 100, 4))

    def test_the_hand_guides_the_pen_search_without_becoming_a_pen(self):
        vision = OpenVision.__new__(OpenVision)
        vision._region = Mock(return_value=[])
        frame = np.zeros((300, 400, 3), np.uint8)
        self.assertEqual(vision.detect(frame, "pen", hand_box=(145, 130, 185, 169)), [])
        self.assertEqual(vision._region.call_count, 2)
        self.assertEqual(vision._region.call_args_list[0].args[1], (0, 0, 400, 300))
        self.assertLess(vision._region.call_args_list[1].args[1][2], 400)

    def test_pickup_prefers_the_grounded_case_at_the_hand_over_the_case_on_the_desk(self):
        vision = OpenVision.__new__(OpenVision)
        vision.scene = Mock()
        vision.scene.tool_verifier.case_margins.side_effect = lambda image, items: [1.] * len(items)
        frame = np.zeros((400, 600, 3), np.uint8)
        phrase = "pencil case"
        desk = Detection(phrase, .87, (330, 160, 510, 215))
        held = Detection(phrase, .63, (65, 102, 188, 160))
        hand = (65, 98, 90, 124)
        vision._region = Mock(side_effect=[[desk], [held]])
        self.assertEqual(vision.detect(frame, phrase, hand_box=hand, prefer_grip=True), [held])
        vision._region = Mock(side_effect=[[desk], [held]])
        self.assertEqual(vision.detect(frame, phrase, hand_box=hand), [desk, held])
        vision._region = Mock(side_effect=[[], []])
        self.assertEqual(vision.detect(frame, phrase, hand_box=hand, prefer_grip=True), [])

    def test_case_proposal_requires_crop_support_against_storage_box_even_at_recovery(self):
        vision = OpenVision.__new__(OpenVision)
        vision.scene = Mock()
        phrase = "pencil case"
        box = Detection(phrase, .71, (18, 32, 120, 87))
        case = Detection(phrase, .43, (155, 55, 285, 107))
        vision._region = Mock(return_value=[box, case])
        vision.scene.tool_verifier.case_margins.return_value = [-4., 1.3]
        self.assertEqual(vision.detect(np.zeros((200, 300, 3), np.uint8), phrase, recovery=True), [case])

    def test_weak_recovery_case_needs_matching_extents_at_two_scales(self):
        vision = OpenVision.__new__(OpenVision)
        vision.scene = Mock()
        vision.scene.tool_verifier.case_margins.side_effect = lambda frame, items: [1.0] * len(items)
        frame = np.zeros((200, 300, 3), np.uint8)
        weak = Detection("pencil case", .22, (55, 60, 141, 83))
        vision._region = Mock(return_value=[weak])
        self.assertEqual(vision.detect(frame, "pencil case", recovery=True), [])
        self.assertEqual(vision.detect(frame, "pencil case", recovery=True, scan_index=0), [weak])

    def test_accelerator_initialization_failure_uses_offline_fallback(self):
        for backend in ("cuda", "mps"):
            with self.subTest(backend=backend):
                v = OpenVision.__new__(OpenVision)
                v._load_torch = Mock(side_effect=RuntimeError("device driver unavailable"))
                v._load_fallback = Mock()
                v._start_backend(backend)
                v._load_fallback.assert_called_once_with()
                self.assertIn("device driver unavailable", v.fallback_reason)

    @unittest.skipUnless(os.environ.get("ROBOT_EYE_REPLAY_FIXTURES"), "optional saved-camera/model replay")
    def test_local_model_finds_whole_mouse_and_rejects_zipper_in_each_crop(self):
        import cv2
        root = Path(os.environ["ROBOT_EYE_REPLAY_FIXTURES"])
        mouse = cv2.imread(str(root / "user-mouse.png"))
        zipper = cv2.imread(str(root / "zipper.png"))
        engine = OpenVision()
        found = engine.detect(mouse, "find the white computer mouse")
        self.assertTrue(found and intersection_over_union(found[0].box, (265, 316, 524, 425)) > .70)
        for tile in range(10):
            with self.subTest(tile=tile):
                self.assertFalse(engine.detect(zipper, "white computer mouse", scan_index=tile))
