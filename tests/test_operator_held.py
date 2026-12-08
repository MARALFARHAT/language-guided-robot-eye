import unittest
from unittest.mock import Mock

import numpy as np

from eye_logic import Detection
from operator_grip import GripEvidence
from operator_held import HeldObjectRecognizer, _contact


class HeldObjectTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((200, 240, 3), np.uint8)
        self.hand = Detection("hand", .85, (80, 60, 150, 130))
        self.engine = Mock()
        self.engine.detect.return_value = []
        self.scene = self.engine.scene
        self.scene._proposals.return_value = []
        self.scene._named.return_value = []
        self.scene.tool_verifier.classify.return_value = None
        self.grip = Mock()
        self.grip.check.return_value = None
        self.held = HeldObjectRecognizer(self.engine, self.grip)

    def test_empty_view_does_not_identify_a_desk_item(self):
        answer = self.held.identify(self.frame, [])
        self.assertEqual(answer.state, "no_hand")
        self.assertEqual(answer.detections, ())
        self.scene._proposals.assert_not_called()

    def test_background_traversing_corner_of_large_hand_box_is_excluded(self):
        self.assertFalse(_contact((568, 283, 687, 390), (151, 6, 621, 502)))
        self.assertTrue(_contact((646, 380, 1140, 479), (1052, 360, 1248, 528)))
        self.assertFalse(_contact(self.hand.box, self.hand.box))

    def test_hidden_hand_needs_a_corroborating_fingertip_or_clear_hand(self):
        palm = Detection("hand", .36, (80, 60, 150, 130))
        fingers = Detection("fingers", .28, (86, 67, 105, 79))
        mouse = Detection("computer mouse", .71, (86, 62, 160, 104))
        anatomy = [palm]
        self.scene._named.side_effect = lambda _, terms, region=None: (
            anatomy if "fingertips" in terms else [mouse]
        )
        self.scene.tool_verifier.classify.return_value = [("computer mouse", .8)]
        self.assertEqual(self.held.identify(self.frame, []).state, "no_hand")
        anatomy.append(fingers)
        self.assertEqual(self.held.identify(self.frame, []).detections[0].label, "computer mouse")

    def test_held_open_vocabulary_proposal_requires_grounding(self):
        obj = Detection("harmonica", .71, (100, 66, 172, 110))
        self.scene._proposals.return_value = [obj]
        self.assertEqual(self.held.identify(self.frame, [self.hand]).state, "uncertain")
        def ground(frame, terms, region=None):
            return [obj] if "harmonica" in terms else []
        self.scene._named.side_effect = ground
        answer = self.held.identify(self.frame, [self.hand])
        self.assertEqual((answer.state, answer.detections[0].label), ("detected", "harmonica"))

    def test_handlike_mouse_is_rejected_and_multiple_objects_are_ambiguous(self):
        mouse = Detection("computer mouse", .81, (86, 62, 160, 104))
        self.scene._named.return_value = [mouse]
        self.scene.tool_verifier.classify.return_value = [("hand", 1.2)]
        self.assertEqual(self.held.identify(self.frame, [self.hand]).state, "uncertain")
        second = Detection("key", .73, (86, 100, 123, 140))
        self.scene._named.return_value = [mouse, second]
        self.scene.tool_verifier.classify.return_value = [("computer mouse", .8)]
        answer = self.held.identify(self.frame, [self.hand])
        self.assertEqual((answer.state, answer.detections), ("ambiguous", ()))

    def test_one_mouse_box_with_two_names_uses_its_verified_appearance(self):
        mouse = Detection("computer mouse", .76, (83, 64, 157, 107))
        wrong = Detection("pottery", .83, (85, 63, 157, 109))
        self.scene._proposals.return_value = [wrong]
        self.scene._named.return_value = [mouse, wrong]
        self.scene.tool_verifier.classify.return_value = [("doll", .4)]
        self.grip.check.side_effect = lambda frame, hand, items: GripEvidence(
            False, tuple(d.label for d in items), tuple(d.label == "computer mouse" for d in items))
        answer = self.held.identify(self.frame, [self.hand])
        self.assertEqual(answer.detections, (mouse,))

    def test_confidently_empty_palm_vetoes_a_doll_on_a_shelf(self):
        doll = Detection("rag doll", .79, (93, 42, 128, 94))
        self.scene._proposals.return_value = [doll]
        self.scene._named.return_value = [doll]
        self.grip.check.return_value = GripEvidence(True, ("rag doll",), (False,))
        self.assertEqual(self.held.identify(self.frame, [self.hand]).state, "uncertain")
