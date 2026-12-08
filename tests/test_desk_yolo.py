import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from desk_yolo import CACHE, PROMPTS, predict_yolo


class DeskYoloTests(unittest.TestCase):
    def test_cache_matches_bundled_labels_and_prompts(self):
        with np.load(CACHE, allow_pickle=False) as data:
            self.assertEqual(data["labels"].tolist(), list(PROMPTS))
            self.assertEqual(data["prompts"].tolist(), list(PROMPTS.values()))
            self.assertEqual(data["embeddings"].shape, (1, len(PROMPTS), 512))

    def test_pen_forms_share_one_class_and_preserve_image_coordinates(self):
        names = {0: "pencil", 1: "pen", 2: "retractable ballpoint pen"}
        boxes = SimpleNamespace(cls=np.array([0, 1, 2]), conf=np.array([.4, .5, .6]),
                                xyxy=np.array([[1, 2, 3, 4], [10, 20, 30, 40], [20, 30, 40, 50]]))
        model = Mock()
        model.predict.return_value = [SimpleNamespace(names=names, boxes=boxes)]
        result = predict_yolo(model, np.zeros((60, 60, 3), dtype=np.uint8))
        self.assertEqual([d.label for d in result], ["pencil", "pen", "pen"])
        self.assertEqual(result[-1].box, (20, 30, 40, 50))
        self.assertEqual(result[-1].source, "yoloe")
