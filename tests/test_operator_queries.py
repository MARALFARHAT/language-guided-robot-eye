import unittest

from eye_logic import Detection
from operator_intent_model import TRAINING_CUES, infer_directive
from operator_queries import HELD_QUERY, location_answer, normalize_query, pickup_context


class DeskQueryTests(unittest.TestCase):
    def test_spoken_held_item_questions(self):
        for text in (
            "What is in my hand?",
            "Okay, what’s in my hand?",
            "What am I holding right now?",
            "Can you tell me what I am holding?",
            "Which item is in my right hand?",
            "Robot, please identify the object in my hands.",
            "Try again what is in my hand.",
            "Please try again. What's in my left hand?",
            "Okay, try it again, tell me what I'm holding.",
            "Can you please try again and identify what I am holding?",
            "What is inside my hand? Try again.",
            "Can you see what's in my right hand?",
            "What am I holding again?",
            "Can you see what I have in my hand?",
            "Look, what have I got in my hand?",
            "What do you see in my palm?",
            "What am I holding up?",
        ):
            with self.subTest(text=text):
                self.assertEqual(normalize_query(text), ("identify", HELD_QUERY))

    def test_retries_keep_new_targets_and_never_bind_an_unknown_held_item_to_an_old_target(self):
        self.assertEqual(normalize_query("Try again.", "pencil case"), ("retry", ""))
        self.assertEqual(normalize_query("Please try again: find the mouse."), ("find", "mouse"))
        self.assertEqual(normalize_query("Follow the mouse in my hand."), ("track", "mouse"))
        self.assertEqual(normalize_query("What is in my hand? Follow it.", "pencil case"),
                         ("identify", HELD_QUERY))
        self.assertEqual(normalize_query("What is in my hand? Find the doll.", "pencil case"),
                         ("find", "doll"))

    def test_spoken_tracking_stays_distinct_from_asking_about_a_held_item(self):
        self.assertEqual(normalize_query("Please track the pen."), ("track", "pen"))
        self.assertEqual(normalize_query("Follow my hand."), ("track", "hand"))
        self.assertEqual(normalize_query("Find my hand."), ("find", "hand"))
        self.assertEqual(normalize_query("Track the mouse in my hand."), ("track", "mouse"))
        self.assertEqual(normalize_query("Where are my hand tools?"), ("find", "tools"))

    def test_polite_requests_and_location_questions(self):
        cases = {
            "please track the pen": ("track", "pen"),
            "where are my tools?": ("find", "tools"),
            "where are my doll?": ("find", "doll"),
            "do you see any pencils?": ("find", "pencil"),
            "Could you please tell me where my blue pens are?": ("find", "blue pen"),
            "Can you see my glasses?": ("find", "glasses"),
            "Please find something I can write with.": ("find", "pen"),
            "Could you track a dark green folding fan, please?": ("track", "dark green folding fan"),
            "can you find my keys": ("find", "keys"),
            "track a pair of pliers": ("track", "pair of pliers"),
            "find my hand tools": ("find", "tools"),
            "robot arm": ("track", "robot arm"),
            "Robot, please follow my robot arm": ("track", "robot arm"),
        }
        for text, expect in cases.items():
            with self.subTest(text=text):
                self.assertEqual(normalize_query(text), expect)

    def test_empty_request(self):
        for text in ("", "Please!", "Please track "):
            with self.subTest(text=text), self.assertRaises(ValueError):
                normalize_query(text)

    def test_real_recordings_and_demo_phrases(self):
        prompts = {
            "Follow the pencil case in my hand.": ("track", "pencil case"),
            "Track my hand and keep it in the middle of the frame.": ("track", "hand"),
            "I took the pencil case, now follow it.": ("track", "pencil case"),
            "I took the pencil case, now follow the pencil case.": ("track", "pencil case"),
            "I picked up a pink doll now follow it": ("track", "pink doll"),
            "I've just grabbed a paintbrush. Could you follow that one?": ("track", "paintbrush"),
            "I am holding a blue hand drill.": ("remember", "blue hand drill"),
            "I have my green measuring tape in my left hand.": ("remember", "green measuring tape"),
            "Keep my hand in the middle of the frame": ("track", "hand"),
            "I want the camera to follow my hand so it stays in the middle of what you see.": ("track", "hand"),
            "Put the pencil case in the center of your view.": ("track", "pencil case"),
            "Track the little grey box while I move it around.": ("track", "little grey box"),
            "Go look for something I can drink from.": ("find", "cup"),
            "Find the red kettle and tell me when it is in the middle.": ("find", "red kettle"),
            "Look for an orange and blue juggling ball.": ("find", "orange and blue juggling ball"),
            "Stop following it, please.": ("stop", ""),
            "Don't keep following my hand": ("stop", ""),
        }
        for text, expected in prompts.items():
            with self.subTest(text=text):
                self.assertEqual(normalize_query(text, "pen"), expected)

    def test_refs_use_most_recent_concrete_object(self):
        self.assertEqual(normalize_query("Find that one.", "stapler"), ("find", "stapler"))
        self.assertEqual(normalize_query("Where is it?", "white mouse"), ("find", "white mouse"))
        self.assertEqual(normalize_query("center it", "swimming goggles"), ("track", "swimming goggles"))
        self.assertEqual(normalize_query("I grabbed the red case follow it", "pen"), ("track", "red case"))
        for request, prior in [("follow it", None), ("find this", HELD_QUERY), ("find something", "cup")]:
            with self.subTest(request=request), self.assertRaises(ValueError):
                normalize_query(request, prior)

    def test_pickup_context_and_unfamiliar_nouns(self):
        self.assertTrue(pickup_context("I've just grabbed the orange tape."))
        self.assertTrue(pickup_context("Track the case in my right hand."))
        self.assertFalse(pickup_context("Where is my tape measure?"))
        for text in ("fluorescent orange grommet", "box for a tracking device", "camera lens cap",
                     "tracking sticker for a bike"):
            with self.subTest(text=text):
                self.assertEqual(normalize_query(text), ("track", text))

    def test_learned_intents_on_prefixes_left_out_of_training(self):
        # New command cues and arbitrary target nouns test intent and slot extraction separately.
        examples = [
            ("scan around the desk for", "my violet tea strainer", "find", "violet tea strainer"),
            ("help me spot", "the turquoise pencil case", "find", "turquoise pencil case"),
            ("see whether you can spot", "the small black mouse", "find", "small black mouse"),
            ("take a look on the desk for", "a fountain pen", "find", "fountain pen"),
            ("keep your eyes on", "the orange stapler", "track", "orange stapler"),
            ("stay closely focused on", "my hand", "track", "hand"),
            ("try to keep an eye on", "my green scrunchie", "track", "green scrunchie"),
            ("make the camera keep following", "the red pencil case", "track", "red pencil case"),
        ]
        for cue, target, action, expected in examples:
            with self.subTest(cue=cue):
                self.assertFalse(any(cue in cues for cues in TRAINING_CUES.values()))
                utterance = f"{cue} {target}"
                self.assertEqual(infer_directive(utterance), (action, target))
                self.assertEqual(normalize_query(utterance), (action, expected))

    def test_multiple_tool_locations_and_scoped_absence(self):
        confirmed = [
            Detection("screwdriver", 0.6, (10, 10, 30, 30)),
            Detection("pliers", 0.7, (70, 70, 96, 96)),
        ]
        self.assertEqual(
            location_answer("tools", confirmed, (100, 100, 3)),
            "I see the screwdriver in the upper left and the pliers in the lower right.",
        )
        self.assertEqual(
            location_answer("doll", [], (100, 100, 3)), "I haven’t located the doll in this view."
        )
        self.assertEqual(location_answer("", [], (100, 100, 3)), "")
        center = Detection("doll", 0.9, (40, 40, 60, 60))
        self.assertEqual(
            location_answer("doll", [center], (100, 100, 3)), "I see the doll in the center."
        )
