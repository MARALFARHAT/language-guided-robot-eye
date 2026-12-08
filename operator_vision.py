"""Local, open-vocabulary desk perception. Frames and boxes use native BGR image coordinates."""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import cv2
import numpy as np

from desk_grounded import LAPTOP_ROOT, model_directory
from eye_logic import Detection, TABLETOP_LABELS, choose_target, intersection_over_union
from operator_scene import SceneDetector, TOOL_GROUPS


FIND = re.compile(r"^(?:find|locate|search for|look for|where(?: is|'s| are)|is there|are there|can you (?:see|find))\b", re.I)
TRACK = re.compile(r"^(?:track|follow|lock (?:onto|on to|on)|show me)\b", re.I)
COLOR = re.compile(r"^(black|white|blue|green|red|yellow|pink|orange|purple|brown|gray) (.+)$")
AFFORDANCES = TABLETOP_LABELS | {"pen", "pencil", "marker", "highlighter", "key"}


def parse_prompt(command):
    """Separate operator intent from the object description without a class whitelist."""
    text = " ".join(command.strip().casefold().replace("’", "'").split()).strip(" .!?")
    text = re.sub(r"^please\s+", "", text)
    find = FIND.match(text)
    action = "find" if find else "track"
    verb = find or TRACK.match(text)
    if verb:
        text = text[verb.end():].strip()
    text = re.sub(r"^(?:the|my|a|an|any|some)\s+", "", text)
    # Grounding DINO uses periods as phrase delimiters.
    text = " ".join(re.sub(r"[.!?;]+", " ", text).strip(" \"'").split())
    if not text or len(text) > 180:
        raise ValueError("Enter an object description of 1 to 180 characters.")
    if re.match(r"^(?:something|anything|what (?:can|could|should) i)\b", text):
        resolved, _ = choose_target(text, AFFORDANCES, use_llm=False, vocabulary=AFFORDANCES)
        if resolved:
            text = resolved
    return action, text


# Expansion is optional. Unknown terms go through exactly the same detector.
# Add equally specific names only. For example, "black pen" must retain "black".
SYNONYMS = {
    "mouse": ("computer mouse", "wireless mouse"),
    "computer mouse": ("wireless computer mouse",),
    "wireless mouse": ("wireless computer mouse",),
    "doll": ("toy doll", "toy figurine"),
    "glasses": ("eyeglasses", "spectacles"),
    "keys": ("metal keys", "key ring"),
    "pencil case": ("zippered fabric pouch",),
    "pen": ("ballpoint pen",),
    "pencil": ("wooden pencil", "mechanical pencil"),
    "coffee mug": ("coffee cup with handle",),
    "phone charger": ("phone charging adapter",),
}
RIVALS = {
    "mouse": ("pencil case", "pen", "toy figurine"),
    "pen": ("pencil", "pencil case", "wire"),
    "pencil": ("ballpoint pen", "pencil case", "jumper wire", "electrical cable", "hand tool"),
    "pencil case": ("storage box", "camera with a strap", "hand", "computer mouse", "pen", "paper"),
    "phone": ("pencil case", "remote control"),
    "charger": ("charging cable", "computer mouse"),
    "scissors": ("wires", "pen", "screwdriver"),
}


def prompt_phrases(phrase):
    positives = [phrase]
    for suffix in sorted(SYNONYMS, key=len, reverse=True):
        if phrase == suffix or phrase.endswith(" " + suffix):
            prefix = phrase[:-len(suffix)]
            positives.extend(prefix + alias for alias in SYNONYMS[suffix])
            break
    rivals = ()
    for suffix in sorted(RIVALS, key=len, reverse=True):
        if phrase == suffix or phrase.endswith(" " + suffix):
            rivals = RIVALS[suffix]
            break
    color = COLOR.match(phrase)
    if color:
        # Sharing the noun in competing descriptions requires evidence for its
        # requested color. Grounding on the noun alone often labels any pen black.
        options = ("black", "white", "blue", "red", "green")
        rivals += tuple(f"{alternative} {color[2]}" for alternative in options if alternative != color[1])
        if color[1] == "white":
            # A white body under blue webcam lighting may ground on the noun.
            # This proposal must independently pass the surface check below.
            positives.append(color[2])
    return tuple(dict.fromkeys(positives)), rivals


def grip_searchable(phrase):
    return any(phrase == item or phrase.endswith(" " + item) for item in ("pen", "pencil case"))


def near_grip(box, hand):
    """Allow a small gap between fingertip and item bounding boxes."""
    x1, y1, x2, y2 = box
    hx1, hy1, hx2, hy2 = hand
    gap = max(hx1 - x2, x1 - hx2, hy1 - y2, y1 - hy2, 0)
    return gap <= .12 * min(hx2 - hx1, hy2 - hy1)


def scan_region(width, height, index):
    """Overlapping corner and center crops cover both scales over a ten-frame cycle."""
    scale = (.72, .55)[(index // 5) % 2]
    u, v = ((0, 0), (1, 0), (1, 1), (0, 1), (.5, .5))[index % 5]
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = round((width-w) * u), round((height-h) * v)
    return x, y, x+w, y+h


def suppress_overlap(matches):
    keep = []
    for item in sorted(matches, key=lambda d: d.confidence, reverse=True):
        if not any(intersection_over_union(item.box, prev.box) > .5 for prev in keep):
            keep.append(item)
    return keep


def acquire_candidates(full, tile, frame_area, has_color):
    """Require corroboration before treating a weak small detail as a new object.

    A strong small instance can stand alone. Independent agreement across image
    scales can also confirm one even when both detections are below that cutoff.
    """
    accepted = []
    for detections, other, from_tile in ((full, tile, False), (tile, full, True)):
        for d in detections:
            x1, y1, x2, y2 = d.box
            small = (x2-x1)*(y2-y1) < .012*frame_area
            other_score = max((e.confidence for e in other
                               if intersection_over_union(d.box, e.box) >= .40), default=0.)
            peak = max(d.confidence, other_score)
            if small:
                if d.confidence < .50 and not (min(d.confidence, other_score) >= .30 and peak >= .38):
                    continue
            elif from_tile:
                if d.confidence < .40 and not (other_score >= .24 and peak >= .32):
                    continue
            elif d.confidence < (.295 if has_color else .32):
                continue
            accepted.append(d)
    return accepted


def neutral_surface(frame, box, color, reference):
    """Reject strongly incompatible tones inside the object, away from the background."""
    x1, y1, x2, y2 = (round(v) for v in box)
    patch = frame[y1:y2, x1:x2]
    if not patch.size:
        return False
    sample = cv2.resize(patch, (32, 32), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[-1:1:32j, -1:1:32j]
    pixels = sample[(xx/.77)**2 + (yy/.67)**2 <= 1] / reference
    brightness = pixels.mean(1)
    chroma = (pixels.max(1)-pixels.min(1)) / np.maximum(pixels.max(1), .01)
    if color == "white":
        return float(np.mean((brightness >= .53) & (chroma < .62))) >= .36
    return float(np.mean((brightness < .47) & ((chroma < .55) | (brightness < .18)))) >= .35


class OpenVision:
    def __init__(self, model_dir=None, backend="auto", onnx_model=None):
        self.path = model_directory(model_dir)
        deps = Path(os.environ.get("ROBOT_EYE_DINO_DEPS") or LAPTOP_ROOT / "deps")
        if deps.is_dir() and str(deps) not in sys.path:
            sys.path.insert(0, str(deps))
        import torch
        from transformers import AutoProcessor

        if backend not in {"auto", "cuda", "mps", "onnx", "cpu"}:
            raise ValueError(f"Unknown detector backend {backend}")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(self.path, local_files_only=True, use_fast=False)
        self.model = None
        self.session = None
        self.fallback_reason = ""
        self.last_latency_ms = 0.
        self.scene = SceneDetector(self)
        self.onnx_path = Path(onnx_model or os.environ.get("ROBOT_EYE_DINO_ONNX") or self.path / "onnx/model_uint8.onnx")
        if backend == "auto":
            if torch.cuda.is_available():
                backend = "cuda"
            elif torch.backends.mps.is_available():
                backend = "mps"
            elif self.onnx_path.is_file() and importlib.util.find_spec("onnxruntime"):
                backend = "onnx"
            else:
                backend = "cpu"
        self._start_backend(backend)

    def _start_backend(self, backend):
        if backend == "onnx":
            self._load_fallback()
        else:
            try:
                self._load_torch(backend)
            except (RuntimeError, AssertionError, NotImplementedError) as exc:
                if backend == "cpu":
                    raise
                self.fallback_reason = f"{backend.upper()} unavailable: {exc}"
                self._load_fallback()

    def _load_fallback(self, skip_onnx=False):
        if not skip_onnx and self.onnx_path.is_file():
            try:
                import onnxruntime as ort
                providers = [s for s in ("OpenVINOExecutionProvider", "CPUExecutionProvider")
                             if s in ort.get_available_providers()]
                options = ort.SessionOptions()
                options.intra_op_num_threads = min(6, os.cpu_count() or 1)
                self.session = ort.InferenceSession(str(self.onnx_path), options, providers=providers)
                names = {output.name for output in self.session.get_outputs()}
                if not {"logits", "pred_boxes"}.issubset(names):
                    raise ValueError("Incompatible Grounding DINO ONNX outputs")
                image_port = next(i for i in self.session.get_inputs() if i.name == "pixel_values")
                h, w = image_port.shape[-2:]
                self.onnx_image_size = {"height": h, "width": w} if isinstance(w, int) and isinstance(h, int) else None
                self.device = "onnx"
                self.backend = f"Grounding DINO Tiny · ONNX {self.session.get_providers()[0].replace('ExecutionProvider', '')}"
                self.model = None
                return
            except Exception as exc:
                self.session = None
                self.fallback_reason = (self.fallback_reason + f" ONNX unavailable: {exc}").strip()
        self._load_torch("cpu")

    def _load_torch(self, device):
        from transformers import AutoModelForZeroShotObjectDetection
        if self.model is None:
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.path, local_files_only=True).eval()
        self.model = self.model.to(device)
        self.device = device
        self.backend = "Grounding DINO Tiny · " + device.upper()

    @lru_cache(maxsize=32)
    def _encode(self, phrase):
        positives, rivals = prompt_phrases(phrase)
        caption, spans = self._caption(positives + rivals)
        return caption, spans, len(positives)

    @lru_cache(maxsize=40)
    def _caption(self, phrases):
        caption = ". ".join(phrases) + "."
        tokenizer = self.processor.tokenizer
        ids = tokenizer(caption)["input_ids"]
        if len(ids) > 256:
            raise ValueError("Object description is too long for Grounding DINO.")
        period = tokenizer.convert_tokens_to_ids(".")
        spans, start = [], 1
        for _ in phrases:
            end = ids.index(period, start)
            spans.append(range(start, end))
            start = end + 1
        return caption, spans

    def _forward(self, rgb, caption, spans):
        if self.session is not None:
            kwargs = {"size": self.onnx_image_size} if self.onnx_image_size else {}
            inputs = self.processor(images=rgb, text=caption, return_tensors="np", **kwargs)
            args = {}
            for port in self.session.get_inputs():
                dtype = {"tensor(int64)": np.int64, "tensor(bool)": bool, "tensor(float)": np.float32,
                         "tensor(int32)": np.int32}[port.type]
                args[port.name] = np.asarray(inputs[port.name], dtype=dtype)
            logits, boxes = self.session.run(["logits", "pred_boxes"], args)
            probabilities = 1 / (1 + np.exp(-np.clip(logits[0], -70, 70)))
            return np.stack([probabilities[:, rng].mean(1) for rng in spans], 1), boxes[0]
        inputs = self.processor(images=rgb, text=caption, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
            probabilities = outputs.logits[0].sigmoid()
            scores = self.torch.stack([probabilities[:, rng].mean(1) for rng in spans], 1)
            return scores.cpu().numpy(), outputs.pred_boxes[0].cpu().numpy()

    def _predict(self, rgb, caption, spans):
        while True:
            try:
                return self._forward(rgb, caption, spans)
            except Exception as exc:
                if self.device == "cpu":
                    raise
                self.fallback_reason = (self.fallback_reason + f" {self.device.upper()} inference failed: {exc}").strip()
                self.session = None
                self._load_fallback(skip_onnx=self.device == "onnx")

    def _region(self, frame, region, phrase, threshold):
        left, top, right, bottom = region
        width, height = right-left, bottom-top
        caption, spans, positive_count = self._encode(phrase)
        rgb = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2RGB)
        scores, boxes = self._predict(rgb, caption, spans)
        target = scores[:, :positive_count].max(1)
        # Similar color phrases distribute token scores across more descriptions.
        has_color = bool(COLOR.match(phrase))
        active = target >= (threshold - .025 if has_color else threshold)
        if scores.shape[1] > positive_count:
            active &= target >= scores[:, positive_count:].max(1) + (.05 if has_color else .085)
        result = []
        for score, (cx, cy, w, h) in zip(target[active], boxes[active]):
            x1, y1, x2, y2 = np.clip((cx-w/2, cy-h/2, cx+w/2, cy+h/2), 0, 1)
            # Partial objects cut by an artificial crop edge give misleading centroids.
            if ((left and x1 < .014) or (top and y1 < .014)
                or (right < frame.shape[1] and x2 > .986) or (bottom < frame.shape[0] and y2 > .986)):
                continue
            if (x2-x1)*width < 4 or (y2-y1)*height < 4:
                continue
            mapped = (left+x1*width, top+y1*height, left+x2*width, top+y2*height)
            result.append(Detection(phrase, float(score), tuple(float(x) for x in mapped), "grounding dino"))
        return result

    def discover(self, bgr_frame):
        """Inventory the visible scene without selecting an object or moving the camera."""
        started = perf_counter()
        objects = self.scene.discover(bgr_frame)
        self.last_latency_ms = (perf_counter() - started) * 1000
        return objects

    def detect(self, bgr_frame, prompt, *, scan_index=None, recovery=False, hand_box=None, prefer_grip=False):
        started = perf_counter()
        if bgr_frame is None or bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3 or not bgr_frame.size:
            raise ValueError("Expected a non-empty BGR camera frame.")
        _, phrase = parse_prompt(prompt)
        h, w = bgr_frame.shape[:2]
        if phrase in TOOL_GROUPS:
            tools = self.scene.tools(bgr_frame, recovery=recovery)
            if scan_index is not None:
                tools.extend(self.scene.tools(bgr_frame, scan_region(w, h, scan_index), recovery))
            self.last_latency_ms = (perf_counter() - started) * 1000
            return suppress_overlap(tools)
        color = COLOR.match(phrase)
        full = self._region(bgr_frame, (0, 0, w, h), phrase, .20 if recovery else .25)
        tile = []
        grip_hint = hand_box is not None and grip_searchable(phrase)
        if grip_hint and not any(d.confidence >= .45 and near_grip(d.box, hand_box) for d in full):
            # A strong detection on the table can coexist with a second, partly
            # covered item in the hand. Look around the grip at a larger scale.
            x1, y1, x2, y2 = hand_box
            pad = max(.12 * min(w, h), 1.5 * max(x2-x1, y2-y1))
            grip = max(0, int(x1-pad)), max(0, int(y1-pad)), min(w, int(x2+pad)), min(h, int(y2+pad))
            if 0 < (grip[2]-grip[0]) * (grip[3]-grip[1]) < .85 * w*h:
                tile = self._region(bgr_frame, grip, phrase, .30)
        if scan_index is not None and not tile:
            roi = scan_region(w, h, scan_index)
            tile = self._region(bgr_frame, roi, phrase, .20 if recovery else .25)
        detections = full + tile if recovery else acquire_candidates(full, tile, w*h, bool(color))
        if color and color[1] in ("white", "black") and detections:
            # Per-channel reference makes this tolerant of exposure and webcam tint.
            swatch = cv2.resize(bgr_frame, (64, 48), interpolation=cv2.INTER_AREA)
            reference = np.maximum(np.percentile(swatch, 90, axis=(0, 1)), 48)
            detections = [d for d in detections if neutral_surface(bgr_frame, d.box, color[1], reference)]
        if (phrase == "pencil case" or phrase.endswith(" pencil case")) and detections:
            # A weak recovery box can pick up just the zipper or shelf edge.
            # Retain it only if both image scales agree on its extent.
            if recovery:
                detections = [d for d in detections if d.confidence >= .25 or (
                    any(intersection_over_union(d.box, other.box) >= .45 for other in full)
                    and any(intersection_over_union(d.box, other.box) >= .45 for other in tile))]
            detections = suppress_overlap(detections)
            margins = self.scene.tool_verifier.case_margins(bgr_frame, detections)
            if margins is None:
                detections = [d for d in detections if d.confidence >= .40]
            else:
                # A strongly grounded whole case can look ambiguous in a tight crop.
                # Weak proposals must also beat storage boxes, hands and other look-alikes.
                detections = [d for d, margin in zip(detections, margins)
                              if margin >= 0 or (d.confidence >= .55 and margin >= -1.)]
        if grip_hint and prefer_grip:
            held = [d for d in detections if near_grip(d.box, hand_box)]
            if held:
                detections = held
        self.last_latency_ms = (perf_counter()-started)*1000
        return suppress_overlap(detections)
