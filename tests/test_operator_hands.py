import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from operator_hands import HAND_MODEL, HandLocator


BENCH = Path(__file__).resolve().parents[1] / "docs/demo/operator-console"


class HandLocatorTests(unittest.TestCase):
    def test_missing_optional_assets_yields_no_boxes(self):
        with TemporaryDirectory() as tmp:
            absent = Path(tmp) / "absent"
            locator = HandLocator(model_path=absent, example_path=absent)
            self.assertTrue(locator.error)
            self.assertEqual(locator.detect(np.zeros((80, 112, 3), np.uint8)), [])

    @unittest.skipUnless((BENCH / "view-138.jpg").is_file() and HAND_MODEL.is_file(),
                         "requires recorded desk images and hand weights")
    def test_held_out_partial_grip_general_hand_and_no_hand_controls(self):
        locator = HandLocator()
        self.assertFalse(locator.error)
        # The appearance example uses the 122-degree view. Only the 138-degree
        # pickup is scored here, and a separate tool-holding frame tests YOLO.
        held = cv2.imread(str(BENCH / "scene-discovery/held-pen-view-138.jpg"))
        found = locator.detect(held)
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0].label, found[0].source), ("hand", "grip appearance"))
        x, y, right, bottom = found[0].box
        self.assertLess(x, 1160)
        self.assertGreater(x, 990)
        self.assertTrue(y < 425 < bottom and x < 1160 < right)
        general = cv2.imread(str(BENCH / "scene-discovery/tool-in-hand.jpg"))
        detections = locator.detect(general)
        self.assertTrue(any(d.source == "hand YOLO" and d.box[0] < 40 and d.box[1] > 100
                            for d in detections))
        for filename in ("view-090.jpg", "view-106.jpg", "view-122.jpg", "view-138.jpg"):
            with self.subTest(filename=filename):
                scene = cv2.imread(str(BENCH / filename))
                self.assertEqual(locator.detect(scene), [])
