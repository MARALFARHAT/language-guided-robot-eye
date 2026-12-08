"""Locate two user-identified items by their appearance on this particular desk."""

from pathlib import Path

import cv2
import numpy as np

from eye_logic import Detection


class DeskExamples:
    """Multiscale matching of the visible parts of the case and capped writing tool."""

    def __init__(self, directory=None):
        directory = Path(directory or Path(__file__).resolve().parent / "models" / "desk-examples")
        self.templates = {}
        for label, file, left, minimum_score in (
                ("pencil case", "pencil-case.png", 0, .84),
                ("pencil case", "pencil-case-graphic.png", 0, .84),
                ("writing tool", "pink-writing-tool.png", 35, .84),
                ("writing tool", "pink-writing-tool-barrel.png", 0, .94)):
            crop = cv2.imread(str(directory / file))
            if crop is None:
                raise FileNotFoundError(directory / file)
            sizes = self.templates.setdefault(label, [])
            for scale in (.36, .43, .50, .58, .68, .80):
                resized = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                # The left end of this writing tool can be outside the camera's image.
                offset = round(left * scale)
                part = resized[:, offset:]
                gray = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
                partial_barrel = file == "pink-writing-tool-barrel.png"
                grid = (16, 12) if partial_barrel else (8, 8)
                expected = cv2.resize(part, grid, interpolation=cv2.INTER_AREA).astype(np.float32)
                pink = None
                if partial_barrel:
                    blue, green, red = cv2.split(expected)
                    pink = (red - green >= 14) & (blue - green >= 4) & (red >= 80)
                    if pink.sum() < 8:
                        raise ValueError(f"Writing-tool exemplar has too few pink pixels: {file}")
                sizes.append((gray, offset, minimum_score, expected, pink))

    def detect(self, frame):
        height, width = frame.shape[:2]
        ratio = min(640 / width, 1.0)
        image = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detections = []
        for label, sizes in self.templates.items():
            best = None
            for template, offset, minimum_score, expected, pink in sizes:
                h, w = template.shape
                if h > image.shape[0] or w > image.shape[1]:
                    continue
                scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < minimum_score or (best is not None and score <= best.confidence):
                    continue
                patch = image[y:y+h, x:x+w]
                # Normalized correlation ignores absolute color; confirm both color and texture.
                actual = cv2.resize(patch, expected.shape[1::-1], interpolation=cv2.INTER_AREA).astype(np.float32)
                if np.abs(actual - expected).mean() > 16:
                    continue
                if pink is not None:
                    blue, green, red = actual[pink].T
                    same_color = (red - green >= 9) & (blue - green >= 2) & (red > blue)
                    if same_color.mean() < .7:
                        continue
                box = (max(0, x-offset)/ratio, y/ratio, (x+w)/ratio, (y+h)/ratio)
                best = Detection(label, score, box, source="bench example")
            if best is not None:
                detections.append(best)
        return detections
