"""Intent selection, box association and angular corrections for the robot eye."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from math import copysign


Box = tuple[float, float, float, float]  # left, top, right, bottom, in pixels
TABLETOP_LABELS = frozenset({
    "apple", "banana", "book", "bottle", "bowl", "broccoli", "cake", "carrot",
    "cell phone", "clock", "cup", "donut", "fork", "keyboard", "laptop", "mouse",
    "orange", "pizza", "remote", "sandwich", "spoon", "toothbrush", "vase",
    "wine glass",
})
MIN_TRACK_IOU = 0.20
MIN_ALIAS_IOU = 0.55


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: Box
    source: str = "detector"


# Candidate order sets the preference when several objects serve the same need.
_INTENT_RULES = (
    (("thirsty", "drink from", "drinking from", "drink", "drinking", "sip"), ("cup", "bottle", "wine glass")),
    (("read", "reading", "novel"), ("book",)),
    (("call", "calling", "text someone"), ("cell phone",)),
    (("write an email", "type", "typing"), ("laptop", "keyboard")),
    (("write with", "write a note", "write on paper", "take notes", "use to write",
      "writing tool", "writing utensil", "writing instrument"),
     ("pen", "pencil", "marker", "highlighter", "writing tool")),
    (("cut the paper", "cut this paper", "cut paper", "cutting paper"), ("scissors",)),
    (("tell the time", "tell time", "check the time", "what time"), ("clock", "watch")),
    (("sit down", "sit on", "sit", "sitting"), ("chair", "sofa", "bench", "stool")),
    (("unlock the door", "unlock a door", "unlock my door", "unlock the lock", "unlock"), ("key",)),
    (("hungry", "eat", "eating", "snack", "food", "edible"),
     ("banana", "apple", "orange", "sandwich", "pizza", "carrot", "broccoli", "cake", "donut")),
)
# A detector can use a different name for the object named in a request.
_NAME_GROUPS = (
    ("cup", "coffee cup", "mug", "coffee mug", "teacup", "tea cup", "paper cup", "insulated cup"),
    ("bottle", "water bottle", "drinking bottle"),
    ("cell phone", "phone", "cellphone", "smartphone", "smart phone", "mobile", "mobile phone"),
    ("laptop", "computer", "notebook computer", "laptop computer"),
    ("scissors", "pair of scissors", "scissor"),
    ("sofa", "couch"),
    ("key", "keys", "door key", "house key"),
    ("tape", "adhesive tape", "sticky tape"),
    ("pen", "ballpoint pen", "ballpoint", "ball pen"),
    ("pencil", "mechanical pencil", "graphite pencil"),
    ("marker", "marker pen", "felt tip pen"),
    ("pencil case", "pencil pouch", "pen case", "pen pouch"),
)
_ALIASES = {name: group for group in _NAME_GROUPS for name in group}
_NEGATION = re.compile(
    r"\b(?:no|not|none|never|nothing|without|except|avoid|cancel|skip|ignore|\w+n['’]t)\b"
    r"|(?<!bus )\bstop\b(?![\s_-]+(?:signs?|lights?)\b)", re.I,
)
_REQUEST_PREFIX = re.compile(
    r"^(?:(?:(?:can|could|would) you|please|find|locate|show me|look for|where is|where are|"
    r"track|focus on|point at|a|an|the|my|this|that)\s+)+"
)
_LOCATION_PHRASE = re.compile(r"\s+(?:next to|beside|near|behind|in front of|on top of)\s+")


def _name(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def _keywords(intent: str, choices: frozenset[str], vocabulary: frozenset[str]) -> str | None:
    subject = _REQUEST_PREFIX.sub("", _name(intent))
    subject = _LOCATION_PHRASE.split(subject, maxsplit=1)[0]
    words = f" {subject} "
    # Keep the detector's spelling for display, logging and box association.
    visible = {_name(label): label for label in sorted(choices)}

    def resolve(name):
        if name in visible:
            return visible[name]
        return next((visible[alias] for alias in _ALIASES.get(name, ()) if alias in visible), None)

    known = {_name(label) for label in vocabulary} | _ALIASES.keys()
    if subject in known:
        return resolve(subject)

    # In "something to cut paper", paper is the material, not the requested object.
    # Some open-vocabulary models even contain literal class names such as "drink".
    object_words = words
    preferred = ()
    for phrases, labels in _INTENT_RULES:
        for phrase in phrases:
            token = f" {phrase} "
            if token in object_words:
                object_words = object_words.replace(token, " ")
                if not preferred:
                    preferred = labels

    generic_request = re.search(r"\b(?:something|anything|what can i|what could i|what should i)\b", words)
    if not (preferred and generic_request):
        named = [name for name in known if name and f" {name} " in object_words]
        if named:
            # Specifically asking for an absent mouse pad must not select a visible mouse.
            requested = min(named, key=lambda name: (-len(name.split()), -len(name), object_words.index(f" {name} ")))
            return resolve(requested)
    for label in preferred:
        match = resolve(label)
        if match is not None:
            return match
    return None


def _ask_claude(intent: str, choices: frozenset[str]) -> str:
    from anthropic import Anthropic  # Optional for offline operation.

    with Anthropic(timeout=5.0, max_retries=0) as client:
        reply = client.messages.create(
            model=os.environ.get("ANTHROPIC_MODEL") or "claude-opus-5-5",
            max_tokens=64,
            system=(
                "Select one visible object that satisfies the request. For an explicitly named object, "
                "choose that object or its synonym. If absent, reply NONE. "
                "Reply only with its exact label. If there is no good match, reply NONE."
            ),
            messages=[{"role": "user", "content": json.dumps({
                "request": intent, "visible_labels": sorted(choices),
            }, ensure_ascii=False)}],
        )
    return " ".join(block.text for block in reply.content if block.type == "text").strip()


def choose_target(
    intent: str, visible_labels: Iterable[str], use_llm: bool = True, *,
    vocabulary: Iterable[str] = TABLETOP_LABELS,
) -> tuple[str | None, str]:
    """Return an observed label in the detector vocabulary and the selection method."""
    vocabulary = frozenset(vocabulary)
    allowed = {_name(label) for label in vocabulary}
    choices = frozenset(label for label in visible_labels if _name(label) in allowed)
    if not choices or not intent.strip() or _NEGATION.search(intent):
        return None, "keywords"
    if use_llm and os.environ.get("ANTHROPIC_API_KEY", "").strip():
        try:
            answer = _ask_claude(intent, choices)
        except Exception:
            # Optional service unavailable. The caller logs the mode actually used.
            pass
        else:
            if answer == "NONE":
                return None, "claude"
            if answer in choices:
                return answer, "claude"
    return _keywords(intent, choices, vocabulary), "keywords"


def intersection_over_union(first: Box, second: Box) -> float:
    x1, y1, x2, y2 = first
    u1, v1, u2, v2 = second
    width = max(0.0, min(x2, u2) - max(x1, u1))
    height = max(0.0, min(y2, v2) - max(y1, v1))
    overlap = width * height
    union = (max(0.0, x2 - x1) * max(0.0, y2 - y1)
             + max(0.0, u2 - u1) * max(0.0, v2 - v1) - overlap)
    return overlap / union if union > 0 else 0.0


def match_detection(
    label: str, detections: Iterable[Detection], previous_box: Box | None = None, *,
    vocabulary: Iterable[str] = TABLETOP_LABELS,
) -> Detection | None:
    """Acquire by confidence, then follow the box that most overlaps the prior box."""
    vocabulary = frozenset(vocabulary)
    name = _name(label)
    if label not in vocabulary and not any(_name(raw) == name for raw in vocabulary):
        return None
    if previous_box is None:
        exact = (d for d in detections if d.label == label or _name(d.label) == name)
        return max(exact, key=lambda d: d.confidence, default=None)

    # The open detector sometimes relabels the same cup as "insulated cup".
    # A label change needs stronger box continuity than a usual same-label update.
    aliases = _ALIASES.get(name, ())
    matches = []
    for detection in detections:
        detected_name = _name(detection.label)
        exact = detected_name == name
        if not exact:
            if detected_name not in aliases:
                continue
            if detection.label not in vocabulary and not any(_name(raw) == detected_name for raw in vocabulary):
                continue
        overlap = intersection_over_union(previous_box, detection.box)
        if overlap >= (MIN_TRACK_IOU if exact else MIN_ALIAS_IOU):
            matches.append((overlap, exact, detection.confidence, detection))
    if not matches:
        return None
    return max(matches, key=lambda item: item[:3])[-1]


def servo_step(
    error_px: float, gain: float, sign: int, deadband: float, max_step: int
) -> int:
    """Convert signed image error to an integer degree change for one update."""
    delta = error_px * gain * sign
    if abs(error_px) <= deadband or delta == 0 or max_step <= 0:
        return 0
    magnitude = min(max_step, max(1, round(abs(delta))))
    return int(copysign(magnitude, delta))
