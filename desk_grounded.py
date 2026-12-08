"""Local, text-conditioned second look for the tabletop camera.

Set ROBOT_EYE_DINO_DIR to a local Transformers snapshot of
IDEA-Research/grounding-dino-tiny. Install transformers 4.55.4 in the
interpreter or set ROBOT_EYE_DINO_DEPS to an isolated dependency directory.
Weights and images stay local. The portable model folder is
models/grounding-dino-tiny. Maral's existing installation is also supported.
"""

from functools import lru_cache
import os
from pathlib import Path
import sys

from eye_logic import Detection, intersection_over_union


PROJECT_MODEL = Path(__file__).resolve().parent / "models" / "grounding-dino-tiny"
LAPTOP_ROOT = Path("D:/robot-eye-vision-models")


def model_directory(override=None):
    specified = override or os.environ.get("ROBOT_EYE_DINO_DIR")
    if specified:
        return Path(specified).expanduser()
    laptop_model = LAPTOP_ROOT / "dino"
    if PROJECT_MODEL.is_dir() or not (laptop_model / "model.safetensors").is_file():
        return PROJECT_MODEL
    return laptop_model


PHRASES = {
    "pencil": ("pencil", "wooden pencil", "mechanical pencil"),
    "pen": ("pen", "ballpoint pen"),
    "marker": ("marker pen",),
    "highlighter": ("highlighter", "pink highlighter"),
    "pencil case": ("pencil case", "zippered pencil case"),
    "pouch": ("pouch",),
    "cell phone": ("cell phone",),
    "computer mouse": ("computer mouse", "wireless mouse"),
    "doll": ("toy doll", "toy bear", "animal figurine"),
    "printed picture": ("printed picture",),
    "scissors": ("scissors",),
    "wires": ("jumper wires", "bundle of wires"),
    "screwdriver": ("screwdriver",),
    "cup": ("cup",),
    "cloth": ("cloth",),
}
WRITING = ("pencil", "pen", "marker", "highlighter", "pencil case", "screwdriver", "wires")
CASES = ("pencil case", "pouch", "cell phone", "computer mouse", "pen", "printed picture")
TOYS = ("doll", "printed picture", "pencil case", "computer mouse", "cup", "cloth")
TOOLS = ("scissors", "wires", "screwdriver", "pen", "pencil")


def _classes(target):
    target = target.casefold().strip()
    if target in {"pencil case", "pencil pouch", "cell phone", "phone", "pouch", "mouse", "computer mouse"}:
        return CASES
    if target in {"pencil", "writing tool", "pen", "highlighter", "marker"}:
        return WRITING
    if target in {"doll", "toy", "toy doll", "figurine"}:
        return TOYS
    if target in {"scissors", "wires", "screwdriver"}:
        return TOOLS
    return (target,) + tuple(label for label in ("pencil case", "cell phone", "wires") if label != target)


class DeskGrounded:
    """Return target and competing labels in the original camera coordinates."""

    def __init__(self, model_dir=None, dependency_dir=None):
        path = model_directory(model_dir)
        deps = Path(dependency_dir or os.environ.get("ROBOT_EYE_DINO_DEPS") or LAPTOP_ROOT / "deps")
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"Grounding DINO weights missing at {path}. Run python setup_desk_search.py.")
        if deps.is_dir() and str(deps) not in sys.path:
            sys.path.insert(0, str(deps))
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            path, local_files_only=True
        ).to(self.device).eval()
        self.torch = torch

    @lru_cache(maxsize=16)
    def _prompt(self, classes):
        # Ground each phrase separately. Decoding all high-scoring tokens into a
        # single phrase can produce names like "pencil case cell phone".
        phrases = [(label, phrase) for label in classes for phrase in PHRASES.get(label, (label,))]
        caption = ". ".join(phrase for _, phrase in phrases) + "."
        tokenizer = self.processor.tokenizer
        ids = tokenizer(caption)["input_ids"]
        period = tokenizer.convert_tokens_to_ids(".")
        start = 1  # BERT [CLS] starts this checkpoint's input.
        tokens = []
        for label, _ in phrases:
            end = ids.index(period, start)
            tokens.append((label, list(range(start, end))))
            start = end + 1
        return caption, tokens

    def detect(self, bgr, target):
        import cv2
        import numpy as np

        caption, tokens = self._prompt(_classes(target))
        inputs = self.processor(images=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                text=caption, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
            token_scores = outputs.logits[0].sigmoid()
            phrase_scores = self.torch.stack([token_scores[:, indices].mean(dim=1)
                                              for _, indices in tokens], dim=1)
            keep = phrase_scores.max(dim=1).values >= .20
            scores = phrase_scores[keep].cpu().numpy()
            boxes = outputs.pred_boxes[0][keep].cpu().numpy()
        height, width = bgr.shape[:2]
        matches = []
        for row, (cx, cy, w, h) in zip(scores, boxes):
            coords = np.clip((cx-w/2, cy-h/2, cx+w/2, cy+h/2), 0, 1) * (width, height, width, height)
            if min(coords[2] - coords[0], coords[3] - coords[1]) <= 1:
                continue
            by_label = {}
            for score, (label, _) in zip(row, tokens):
                if score >= .20:
                    by_label[label] = max(float(score), by_label.get(label, 0))
            for label, score in by_label.items():
                matches.append(Detection(label, score, tuple(coords), source="grounding dino"))
        unique = []
        for item in sorted(matches, key=lambda d: d.confidence, reverse=True):
            if not any(d.label == item.label and intersection_over_union(d.box, item.box) > .65 for d in unique):
                unique.append(item)
        return unique
