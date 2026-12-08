from pathlib import Path
import unittest

import cv2
import numpy as np

from desk_examples import DeskExamples


class DeskExamplesTests(unittest.TestCase):
    def setUp(self):
        self.assets = Path(__file__).resolve().parents[1] / "models" / "desk-examples"
        self.examples = DeskExamples(self.assets)

    def test_known_examples_are_localized_after_translation(self):
        scene = np.full((480, 640, 3), 160, np.uint8)
        positions = {
            "pencil case": ("pencil-case.png", 400, 40),
            "writing tool": ("pink-writing-tool.png", 150, 270),
        }
        for filename, x, y in positions.values():
            image = cv2.imread(str(self.assets / filename))
            small = cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            height, width = small.shape[:2]
            scene[y:y+height, x:x+width] = small
        hits = self.examples.detect(scene)
        self.assertEqual({hit.label for hit in hits}, set(positions))
        for hit in hits:
            _, expected_x, expected_y = positions[hit.label]
            self.assertLessEqual(abs(hit.box[0] - expected_x), 2)
            self.assertLessEqual(abs(hit.box[1] - expected_y), 2)
            self.assertEqual(hit.source, "bench example")

    def test_dark_rectangle_and_pink_oval_are_insufficient(self):
        scene = np.full((480, 640, 3), (90, 91, 73), np.uint8)
        cv2.ellipse(scene, (280, 290), (40, 8), 0, 0, 360, (140, 115, 180), -1)
        cv2.rectangle(scene, (100, 220), (165, 309), (16, 12, 11), -1)
        self.assertEqual(self.examples.detect(scene), [])

    def test_two_matching_parts_of_the_case_yield_one_case(self):
        scene = np.full((480, 640, 3), 160, np.uint8)
        for name, x in (("pencil-case-graphic.png", 40), ("pencil-case.png", 240)):
            crop = cv2.imread(str(self.assets / name))
            patch = cv2.resize(crop, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            h, w = patch.shape[:2]
            scene[50:50+h, x:x+w] = patch
            self.assertEqual([hit.label for hit in self.examples.detect(scene)], ["pencil case"])

    def test_partial_barrel_requires_its_color_as_well_as_its_pattern(self):
        scene = np.full((480, 640, 3), 160, np.uint8)
        crop = cv2.imread(str(self.assets / "pink-writing-tool-barrel.png"))
        patch = cv2.resize(crop, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        h, w = patch.shape[:2]
        region = scene[190:190+h, 230:230+w]
        region[:] = patch
        hits = self.examples.detect(scene)
        self.assertEqual([hit.label for hit in hits], ["writing tool"])
        self.assertLessEqual(abs(hits[0].box[0] - 230), 2)
        region[:] = cv2.cvtColor(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        self.assertEqual(self.examples.detect(scene), [])
