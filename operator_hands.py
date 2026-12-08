"""Fast, image-only hand boxes for the live camera overlay.

The general detector is Bingsu/adetailer's hand_yolov8n exported to ONNX.
A local example separately recognizes the two fingertips visible at the edge of
the C270 pickup recording. Both paths measure pixels in the current frame.
"""

from pathlib import Path

import cv2
import numpy as np

from eye_logic import Detection, intersection_over_union


MODELS = Path(__file__).resolve().parent / "models"
HAND_MODEL = MODELS / "hand_yolov8n.onnx"
GRIP_EXAMPLE = MODELS / "desk-examples" / "partial-grip.png"
# Upstream checkpoint SHA256 3991202eb69e9ddcb3b9ba80cdeb41e734ffaf844403d6c9f47d515cd88c6f29
# https://huggingface.co/Bingsu/adetailer/tree/53cc19de382014514d9d4038601d261a7faa9b7b


class HandLocator:
    def __init__(self, model_path=HAND_MODEL, example_path=GRIP_EXAMPLE):
        self.model = None
        self.error = ""
        self.templates = []
        if Path(example_path).is_file():
            patch = cv2.imread(str(example_path))
            if patch is not None:
                for width in (24, 36, 49, 64, 80):
                    height = round(width * patch.shape[0] / patch.shape[1])
                    ref = cv2.resize(patch, (width, height), interpolation=cv2.INTER_AREA)
                    for variant in (ref, cv2.flip(ref, 1)):
                        self.templates.append((cv2.cvtColor(variant, cv2.COLOR_BGR2GRAY),
                                               cv2.cvtColor(variant, cv2.COLOR_BGR2LAB)))
        try:
            import onnxruntime as ort
            if not Path(model_path).is_file():
                raise FileNotFoundError(model_path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.model = ort.InferenceSession(str(model_path), sess_options=opts,
                                              providers=["CPUExecutionProvider"])
            inp = self.model.get_inputs()[0]
            self.input_name = inp.name
            self.input_h, self.input_w = inp.shape[-2:]
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.error = str(exc)

    def _whole_hands(self, frame):
        if self.model is None:
            return []
        height, width = frame.shape[:2]
        k = min(self.input_w / width, self.input_h / height)
        rw, rh = max(1, round(width * k)), max(1, round(height * k))
        x0, y0 = (self.input_w - rw) // 2, (self.input_h - rh) // 2
        canvas = np.full((self.input_h, self.input_w, 3), 114, np.uint8)
        canvas[y0:y0 + rh, x0:x0 + rw] = cv2.resize(frame, (rw, rh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True)
        prediction = self.model.run(None, {self.input_name: blob})[0][0].T
        proposals = []
        for x, y, w, h, score in prediction[prediction[:, 4] >= 0.62]:
            box = np.array([x - w/2 - x0, y - h/2 - y0, x + w/2 - x0, y + h/2 - y0]) / k
            box = tuple(np.clip(box, (0, 0, 0, 0), (width, height, width, height)).tolist())
            if box[2] - box[0] >= 5 and box[3] - box[1] >= 5:
                proposals.append(Detection("hand", float(score), box, "hand YOLO"))
        kept = []
        for item in sorted(proposals, key=lambda d: d.confidence, reverse=True):
            if all(intersection_over_union(item.box, prev.box) < .4 for prev in kept):
                kept.append(item)
        return kept

    def _visible_grip(self, frame):
        if not self.templates:
            return None
        height, width = frame.shape[:2]
        scale = min(1., 320 / width)
        thumb = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(thumb, cv2.COLOR_BGR2LAB)
        best = None
        for ref_gray, ref_lab in self.templates:
            h, w = ref_gray.shape
            if h > gray.shape[0] or w > gray.shape[1]:
                continue
            scores = cv2.matchTemplate(gray, ref_gray, cv2.TM_CCOEFF_NORMED)
            _, similarity, _, (x, y) = cv2.minMaxLoc(scores)
            if similarity < 0.60 or (best and similarity <= best.confidence):
                continue
            delta = cv2.absdiff(lab[y:y + h, x:x + w], ref_lab).mean(axis=(0, 1))
            if delta[0] > 18 or np.hypot(delta[1], delta[2]) > 5.5:
                continue
            box = (x / scale, y / scale, min(width, (x+w) / scale), min(height, (y+h) / scale))
            best = Detection("hand", float(similarity), box, "grip appearance")
        return best

    def detect(self, frame_bgr):
        """Return observed hands in original-frame xyxy pixels. Confidence for the
        'grip appearance' source is template similarity, not a model probability."""
        found = self._whole_hands(frame_bgr)
        grip = self._visible_grip(frame_bgr)
        if grip:
            x, y = (grip.box[0] + grip.box[2]) / 2, (grip.box[1] + grip.box[3]) / 2
            if not any(item.box[0] <= x <= item.box[2] and item.box[1] <= y <= item.box[3]
                       for item in found):
                found.append(grip)
        return sorted(found, key=lambda item: item.confidence, reverse=True)
