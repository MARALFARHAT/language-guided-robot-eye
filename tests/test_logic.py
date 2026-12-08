import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from eye_logic import Detection, choose_target, intersection_over_union, match_detection, servo_step


class GroundingTests(unittest.TestCase):
    def test_writing_tools_and_pencil_cases(self):
        vocab = {"pen", "pencil", "marker", "ballpoint pen", "pencil case", "pencil pouch",
                 "pouch", "laptop", "paper", "can", "highlighter", "writing tool"}
        for request, visible, expected in (
            ("Find something that I can write with", ["pencil case", "pen", "can"], "pen"),
            ("Find something I can write with", ["pencil", "pencil case"], "pencil"),
            ("Find something I can write with", ["marker", "paper"], "marker"),
            ("Find something I can write with", ["highlighter", "paper"], "highlighter"),
            ("Find something that I can write with", ["writing tool", "pencil case"], "writing tool"),
            ("Find the pen", ["writing tool"], None),
            ("Find the pencil", ["writing tool"], None),
            ("Find something I can write with", ["ballpoint pen"], "ballpoint pen"),
            ("Find something I can write with", ["pencil pouch", "paper", "can"], None),
            ("Find the pencil case", ["pencil", "pencil case"], "pencil case"),
            ("Where is the pencil case?", ["pencil pouch", "pen"], "pencil pouch"),
            ("Where is the pencil case?", ["pencil", "pouch"], None),
            ("Find the pencil", ["pen", "pencil case"], None),
            ("Find a pen to write with", ["pencil", "marker"], None),
            ("Find something to write an email with", ["pen", "laptop"], "laptop"),
        ):
            with self.subTest(request=request, visible=visible):
                self.assertEqual(choose_target(request, visible, False, vocabulary=vocab),
                                 (expected, "keywords"))

    def test_open_model_resolves_intents_against_raw_visible_names(self):
        vocab = {"scissors", "paper", "door", "key", "clock", "sofa", "drink", "can", "read",
                 "book", "bed", "coffee_mug", "Water Bottle", "mouse", "mouse pad", "adhesive tape"}
        for request, visible, expected in (
            ("Find something I can drink from", ["can", "coffee_mug", "drink"], "coffee_mug"),
            ("Get my mug", ["coffee_mug"], "coffee_mug"),
            ("Find a water-bottle", ["coffee_mug", "Water Bottle"], "Water Bottle"),
            ("Find a bottle to drink from", ["coffee_mug"], None),
            ("Something to cut paper", ["paper", "scissors"], "scissors"),
            ("Something to cut paper", ["paper"], None),
            ("Something to read before bed", ["bed", "book"], "book"),
            ("I need to unlock the door", ["door", "key"], "key"),
            ("Something I can sit on", ["sofa"], "sofa"),
            ("Tell me what time it is", ["clock"], "clock"),
            ("Get the tape", ["adhesive tape"], "adhesive tape"),
            ("Find the mouse pad", ["mouse", "mouse pad"], "mouse pad"),
            ("Find the mouse pad", ["mouse"], None),
        ):
            with self.subTest(request=request, visible=visible):
                self.assertEqual(choose_target(request, visible, False, vocabulary=vocab),
                                 (expected, "keywords"))

    def test_request_wrappers_and_object_names_that_also_have_other_meanings(self):
        vocab = {"can", "cup", "bus", "bus stop", "stop sign", "key", "coffee table", "drink"}
        for request, visible, expected in (
            ("Find a cup", ["can", "cup"], "cup"),
            ("Look for a bus", ["bus"], "bus"),
            ("Find a stop sign", ["stop sign"], "stop sign"),
            ("Find the bus stop", ["bus stop"], "bus stop"),
            ("Stop tracking the stop sign", ["stop sign"], None),
            ("Can you find the key?", ["key", "can"], "key"),
            ("Find a cup next to the coffee table", ["cup", "coffee table"], "cup"),
            ("Find a drink", ["drink", "cup"], "drink"),
        ):
            with self.subTest(request=request):
                self.assertEqual(choose_target(request, visible, False, vocabulary=vocab),
                                 (expected, "keywords"))

    @patch.dict(os.environ, {"ANTHROPIC_API_KEY": "dummy"})
    @patch("eye_logic._ask_claude", return_value="missing object")
    def test_open_selector_limits_llm_and_fallback_to_visible_candidates(self, ask):
        result = choose_target("find the tape", ["Adhesive Tape", "lamp"], vocabulary=["adhesive_tape"])
        self.assertEqual(result, ("Adhesive Tape", "keywords"))
        ask.assert_called_once_with("find the tape", frozenset({"Adhesive Tape"}))

    def test_offline_demo_requests(self):
        visible = ["book", "cup", "cell phone", "banana", "bottle"]
        for request, expected in (
            ("Find something I can drink from", "cup"),
            ("I'm thirsty", "cup"),
            ("Something to read before bed", "book"),
            ("I need to call my mom", "cell phone"),
            ("What can I eat?", "banana"),
            ("My PHONE, please!", "cell phone"),
            ("Please find a bottle to drink from", "bottle"),
        ):
            with self.subTest(request=request):
                self.assertEqual(choose_target(request, visible, False), (expected, "keywords"))

    def test_requires_a_visible_relevant_label(self):
        for request, visible in (
            ("please find my cup", ["bottle"]),
            ("find a cupcake", ["cup"]),
            ("where is the person", ["person"]),
            ("find a cat", ["cat"]),
            ("find a broom", ["book"]),
            ("don't find a cup", ["cup"]),
            ("avoid cups", ["cup"]),
            ("no match", ["cup"]),
            ("  ", ["cup"]),
            ("Find the cup", []),
        ):
            with self.subTest(request=request):
                self.assertEqual(choose_target(request, visible, False), (None, "keywords"))

    @patch("eye_logic._ask_claude")
    def test_missing_key_and_forced_offline_bypass_sdk(self, ask):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}):
            self.assertEqual(choose_target("drink", ["bottle"]), ("bottle", "keywords"))
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "dummy"}):
            self.assertEqual(choose_target("drink", ["cup"], False), ("cup", "keywords"))
        ask.assert_not_called()

    def test_sdk_request_is_text_only_and_limited_to_available_objects(self):
        sdk = MagicMock()
        response = sdk.Anthropic.return_value.__enter__.return_value.messages.create
        response.return_value.content = [SimpleNamespace(type="text", text="cup")]
        with patch.dict(sys.modules, {"anthropic": sdk}), patch.dict(os.environ, {
            "ANTHROPIC_API_KEY": "dummy", "ANTHROPIC_MODEL": "test-model",
        }):
            self.assertEqual(choose_target("I'm thirsty", ["cup", "person"]), ("cup", "claude"))
        payload = response.call_args.kwargs
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(json.loads(payload["messages"][0]["content"]),
                         {"request": "I'm thirsty", "visible_labels": ["cup"]})
        sdk.Anthropic.assert_called_once_with(timeout=5.0, max_retries=0)

    @patch.dict(os.environ, {"ANTHROPIC_API_KEY": "dummy"})
    @patch("eye_logic._ask_claude")
    def test_unavailable_api_or_invalid_reply_uses_grounded_fallback(self, ask):
        ask.side_effect = [TimeoutError(), "person", "book", "Use the cup!", ""]
        for case in ("timeout", "disallowed", "invisible", "extra text", "empty"):
            with self.subTest(case=case):
                self.assertEqual(choose_target("drink", ["cup", "person"]), ("cup", "keywords"))

    @patch.dict(os.environ, {"ANTHROPIC_API_KEY": "dummy"})
    @patch("eye_logic._ask_claude", return_value="NONE")
    def test_claude_can_decline_to_choose(self, ask):
        self.assertEqual(choose_target("find my car", ["cup"]), (None, "claude"))
        ask.assert_called_once()


class TrackingTests(unittest.TestCase):
    def test_alias_tracking_requires_strong_continuity_and_an_allowed_label(self):
        previous = (0, 0, 40, 40)
        cup = Detection("cup", .71, (8, 0, 48, 40))
        alias = Detection("insulated cup", .94, (1, 0, 41, 40))
        distant = Detection("insulated cup", .99, (19, 0, 59, 40))
        vocab = frozenset({"cup", "insulated cup"})
        self.assertIs(match_detection("cup", [cup, alias], vocabulary=vocab), cup)
        self.assertIsNone(match_detection("cup", [alias], vocabulary=vocab))
        self.assertIs(match_detection("cup", [cup, alias], previous, vocabulary=vocab), alias)
        self.assertIsNone(match_detection("cup", [distant], previous, vocabulary=vocab))
        self.assertIsNone(match_detection("cup", [alias], previous))
    def test_new_model_label_can_be_selected_and_tracked(self):
        vocabulary = frozenset({"adhesive tape"})
        tape = Detection("adhesive_tape", 0.88, (5, 5, 25, 25))
        label, _ = choose_target("find the tape", [tape.label], False, vocabulary=vocabulary)
        self.assertEqual(label, tape.label)
        self.assertIs(match_detection(label, [tape], vocabulary=vocabulary), tape)
        self.assertIsNone(match_detection(label, [tape]))

    def test_acquire_by_confidence_with_requested_label(self):
        cup = Detection("cup", 0.8, (5, 5, 25, 25))
        book = Detection("book", 0.99, (0, 0, 20, 20))
        self.assertIs(match_detection("cup", [book, cup]), cup)
        self.assertIsNone(match_detection("person", [Detection("person", 1.0, cup.box)]))

    def test_overlapping_track_wins_over_higher_confidence_distractor(self):
        old_box = (0, 0, 40, 40)
        tracked = Detection("cup", 0.5, (4, 2, 44, 42))
        other = Detection("cup", 0.99, (55, 0, 95, 40))
        self.assertIs(match_detection("cup", [other, tracked], old_box), tracked)
        self.assertIsNone(match_detection("cup", [other], old_box))
        self.assertIsNone(match_detection("cup", [], old_box))

    def test_iou_handles_edge_contact_and_zero_area(self):
        box = (0, 0, 4, 4)
        self.assertEqual(intersection_over_union(box, box), 1)
        self.assertAlmostEqual(intersection_over_union(box, (2, 0, 6, 4)), 1/3)
        self.assertEqual(intersection_over_union(box, (4, 0, 8, 4)), 0)
        self.assertEqual(intersection_over_union((0, 0, 0, 0), (0, 0, 0, 0)), 0)

    def test_controller_deadband_direction_and_step_limit(self):
        for error, sign, expected in (
            (0, 1, 0), (10, 1, 0), (-10, 1, 0), (11, 1, 1), (-11, 1, -1),
            (62, -1, -2), (1000, 1, 4), (-1000, -1, 4),
        ):
            with self.subTest(error=error, sign=sign):
                self.assertEqual(servo_step(error, 0.03, sign, 10, 4), expected)
        self.assertEqual(servo_step(30, 0, 1, 10, 4), 0)


if __name__ == "__main__":
    unittest.main()
