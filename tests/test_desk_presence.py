import unittest

from desk_presence import PresenceTracker, parse_question
from eye_logic import Detection


BOX = (20, 20, 120, 60)
ELSEWHERE = (200, 200, 300, 240)


def detect(name, confidence=.8, box=BOX, source="detector"):
    return Detection(name, confidence, box, source)


def repeat(tracker, yolo, grounded, n=4):
    return [tracker.update(yolo, grounded) for _ in range(n)]


class DeskPresenceTests(unittest.TestCase):
    def test_requests(self):
        for question, expected in [
                ("Is there any pencil?", "pencil"), ("Find the pencil case", "pencil case"),
                ("Where is the pencil inside the pencil case?", "pencil"), ("Any pens?", "pen"),
                ("Can you see my computer mouse?", "mouse"), ("Where is my doll?", "doll"),
                ("Is there anything I can write with?", "writing tool"), ("find any toys", "toy"),
                ("Find the phone case", None), ("Is there a pencil sharpener?", None),
                ("Don't find the pencil", None), ("hello", None)]:
            with self.subTest(question=question):
                self.assertEqual(parse_question(question), expected)

    def test_presence_absence_reacquisition_without_stale_boxes(self):
        track = PresenceTracker("pencil")
        a, b = [detect("mechanical pencil", .37)], [detect("a wooden pencil", .58)]
        self.assertEqual([r.state for r in repeat(track, [], [], 3)], ["checking", "checking", "not_seen"])
        found = repeat(track, a, b, 3)
        self.assertEqual([r.state for r in found], ["checking", "checking", "detected"])
        self.assertEqual(found[-1].match.box, BOX)
        self.assertEqual(found[-1].match.label, "pencil")
        self.assertIsNone(track.update(a, []).match)
        lost = repeat(track, [], [], 3)
        self.assertEqual(lost[-1].state, "not_seen")
        self.assertTrue(all(r.match is None for r in lost))
        self.assertEqual(repeat(track, a, b, 3)[-1].state, "detected")

    def test_absent_named_pencil_with_case_and_generic_writing_tool_in_view(self):
        seen = [detect("pencil case"), detect("writing tool"), detect("pen", box=ELSEWHERE)]
        track = PresenceTracker("pencil")
        self.assertEqual(repeat(track, seen, seen)[-1].state, "not_seen")

    def test_transient_inconsistent_and_unavailable_evidence(self):
        track = PresenceTracker("mouse")
        item = [detect("computer mouse")]
        self.assertIsNone(track.update(item, item).match)
        self.assertEqual(repeat(track, item, [detect("computer mouse", box=ELSEWHERE)])[-1].state, "unsure")
        self.assertEqual(repeat(track, item, [detect("mouse", .22)])[-1].state, "unsure")
        self.assertEqual(repeat(track, None, [])[-1].state, "unsure")

    def test_single_source_and_known_confusers(self):
        for target, wrong_label in (("scissors", "a bundle of wires"), ("cell phone", "pencil case"),
                                    ("pencil", "screwdriver")):
            with self.subTest(target=target):
                track = PresenceTracker(target)
                self.assertEqual(repeat(track, [detect(target)], [detect(wrong_label)])[-1].state, "unsure")
                self.assertEqual(repeat(track, [detect(wrong_label)], [detect(target)])[-1].state, "unsure")
        self.assertEqual(repeat(PresenceTracker("mouse"), [], [detect("computer mouse", .72)])[-1].state, "detected")

    def test_distinct_target_objects_and_full_boxes(self):
        self.assertEqual(repeat(PresenceTracker("doll"), [detect("stuffed toy", .6)],
                                [detect("a toy figurine", .65)])[-1].match.label, "doll")
        self.assertEqual(repeat(PresenceTracker("doll"), [detect("stuffed toy")],
                                [detect("stuffed toy")])[-1].state, "not_seen")
        partial = [detect("pencil case", .99, (35, 30, 60, 40), "bench example")]
        self.assertEqual(repeat(PresenceTracker("pencil case"), partial, partial)[-1].state, "not_seen")
        track = PresenceTracker("pencil case")
        self.assertEqual(repeat(track, [detect("black pouch", .55)],
                                [detect("zippered pencil case", .55)])[-1].match.box, BOX)
        self.assertEqual(repeat(track, [detect("pencil case", .9, (35, 30, 60, 40))],
                                [detect("pencil case", .6)])[-1].state, "unsure")

    def test_one_frame_cannot_verify_two_different_locations(self):
        track = PresenceTracker("pen")
        repeat(track, [detect("pen")], [detect("pen")], 2)
        observation = [detect("pen", box=ELSEWHERE)]
        result = track.update(observation, observation)
        self.assertEqual(result.state, "checking")
        self.assertIsNone(result.match)

    def test_coherent_grounded_case_survives_low_confidence_class_jitter(self):
        track = PresenceTracker("pencil case")
        case = [detect("pencil case", .68)]
        yolo = ([detect("pouch", .32)], [detect("cell phone", .31)], [],
                [detect("pouch", .27)])
        results = [track.update(d, case) for d in yolo]
        self.assertIsNone(results[2].match)
        self.assertEqual(results[3].state, "detected")
        # A high-confidence, co-located phone requires renewed evidence.
        self.assertEqual(track.update([detect("phone", .81)], case).state, "unsure")
        self.assertIsNone(track.update([], []).match)

    def test_weak_phone_on_a_strong_case_never_generates_yes_or_persistent_checking(self):
        phone = PresenceTracker("cell phone")
        surface = [detect("pencil case", .7)]
        states = [phone.update(boxes, surface).state
                  for boxes in ([], [detect("phone", .31)], [], [], [detect("phone", .31)])]
        self.assertEqual(states[-3:], ["not_seen"] * 3)
        # Merely ambiguous labels that continue to flicker end up uncertain.
        track = PresenceTracker("pen")
        for _ in range(4):
            track.update([detect("pen", .39)], [])
        self.assertEqual(track.update([], []).state, "unsure")

    def test_typed_pen_barrel_supports_only_the_full_pen_extent(self):
        full = (10, 10, 210, 30)
        clip = (70, 16, 130, 23)
        yolo = [detect("pen", .28, clip), detect("marker", .31, (60, 14, 180, 28))]
        grounded = [detect("pen", .40, full), detect("pencil", .24, full)]
        states = repeat(PresenceTracker("pen"), yolo, grounded)
        self.assertTrue(all(r.match is None for r in states[:3]))
        self.assertEqual(states[-1].match.box, full)
        self.assertEqual(states[-1].match.label, "pen")
        self.assertIsNone(repeat(PresenceTracker("pencil"), yolo, grounded)[-1].match)

    def test_barrel_shortcuts_reject_ambiguous_objects_and_unrelated_marks(self):
        full = (10, 10, 210, 30)
        shaft = detect("pen", .28, (65, 15, 130, 23))
        whole = detect("pen", .42, full)
        for first, second in (
                ([shaft], [whole, detect("pencil", .36, full)]),
                ([shaft, detect("marker", .38, full)], [whole]),
                ([shaft, detect("wire", .39, shaft.box)], [whole]),
                ([detect("pen", .4, (70, 15, 85, 20))], [whole]),
                ([detect("pen", .4, (70, 0, 132, 10))], [whole]),
                ([detect("pen", .4, (76, 12, 81, 29))], [whole]),
                ([detect("pen", .4, (65, 15, 130, 23))], [detect("pen", .42, (10, 2, 210, 100))])):
            with self.subTest(first=first, second=second):
                self.assertIsNone(repeat(PresenceTracker("pen"), first, second)[-1].match)
        self.assertIsNone(repeat(PresenceTracker("pencil case"),
                                 [detect("pencil case", .33, shaft.box)],
                                 [detect("pencil case", .52, full)])[-1].match)

    def test_moderate_mouse_scores_need_almost_identical_extents_and_no_conflict(self):
        grounded = [detect("computer mouse", .41)]
        tight = [detect("mouse", .28, (22, 21, 119, 59))]
        self.assertEqual(repeat(PresenceTracker("mouse"), tight, grounded)[-1].state, "detected")
        partial = [detect("mouse", .28, (23, 22, 89, 56))]
        self.assertIsNone(repeat(PresenceTracker("mouse"), partial, grounded)[-1].match)
        self.assertIsNone(repeat(PresenceTracker("mouse"), tight, grounded + [detect("phone", .47)])[-1].match)
        self.assertIsNone(repeat(PresenceTracker("scissors"), [detect("scissors", .28)],
                                 [detect("scissors", .42)])[-1].match)


if __name__ == "__main__":
    unittest.main()
