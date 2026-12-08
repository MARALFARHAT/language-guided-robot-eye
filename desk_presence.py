"""Answer a question using successive, fresh observations of the current camera view."""

from dataclasses import dataclass, replace
import math
import re

from eye_logic import Detection, intersection_over_union


_NAMES = {
    "pencil": ("pencil", "wooden pencil", "graphite pencil", "mechanical pencil", "colored pencil"),
    "pen": ("pen", "writing pen", "ballpoint pen", "gel pen", "ink pen"),
    "pencil case": ("pencil case", "pen case", "pencil pouch", "zippered pencil case"),
    "mouse": ("mouse", "computer mouse", "wireless mouse", "wireless computer mouse"),
    "doll": ("doll", "toy doll", "stuffed doll", "plush doll", "toy figurine", "teddy bear", "toy bear"),
    "toy": ("toy", "stuffed toy", "plush toy"),
    "marker": ("marker", "marker pen", "felt tip pen"),
    "highlighter": ("highlighter", "highlighter pen", "pink highlighter"),
    "writing tool": ("writing tool", "writing implement", "writing utensil"),
    "scissors": ("scissors", "pair of scissors"),
    "cell phone": ("cell phone", "cellphone", "smartphone", "phone", "mobile phone"),
    "screwdriver": ("screwdriver",),
    "cup": ("cup", "mug", "drinking cup", "coffee mug", "insulated cup"),
    "pouch": ("pouch", "black pouch", "zippered pouch", "cosmetic bag"),
    "wires": ("wires", "wire", "cables", "cable", "jumper wires", "electrical wires", "bundle of wires"),
}
TARGETS = frozenset(_NAMES)
_ALIASES = {word: label for label, words in _NAMES.items() for word in words}
for _word, _label in tuple(_ALIASES.items()):
    if not _word.endswith("s"):
        _ALIASES.setdefault(_word + "s", _label)
_ALIASES.update({"mice": "mouse", "computer mice": "mouse", "pouches": "pouch",
                 "pencil pouches": "pencil case"})
_NOUN = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in sorted(_ALIASES, key=len, reverse=True)) + r")\b")
_ALIASES.update({"printed picture": "printed picture", "printed illustration": "printed picture"})
_WRITING = {"pencil", "pen", "highlighter", "marker", "writing tool"}
_WRITING_COMPETITORS = _WRITING | {"screwdriver", "wires", "scissors", "pencil case"}
_SOLO_THRESHOLD = {"scissors": 1.01, "cell phone": 1.01, "pencil case": .65, "pencil": .65}
_CONFLICTS = (
    {"doll", "toy", "printed picture"},
    {"scissors", "wires", "screwdriver"},
    {"cell phone", "pencil case", "pouch", "mouse"},
    {"pen", "pencil", "marker", "highlighter", "pencil case", "screwdriver", "wires"},
)


def _words(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def parse_question(text):
    """Return the requested object independently of whether it appears in the image."""
    words = _words(text)
    if not words or re.search(r"\b(no|not|without|except|ignore|avoid|don t|isn t)\b", words):
        return None
    # A noun after a spatial preposition describes the scene, not the requested object.
    subject = re.split(r"\b(?:inside|in front of|next to|beside|behind|under|near|on top of|in|on)\b",
                       words, maxsplit=1)[0]
    if re.search(r"\b(?:pencil sharpener|pencil holder|mouse pad|mouse trap|phone case|doll house)\b", subject):
        return None
    named = _NOUN.search(subject)
    if named:
        return _ALIASES[named.group()]
    if re.search(r"\b(?:write with|use to write|for writing|to write|taking notes|take notes)\b", words):
        return "writing tool"
    return None


def _model_label(label):
    words = re.sub(r"^(?:a|an|the) ", "", _words(label))
    return _ALIASES.get(words)


def _observations(items):
    result = []
    for item in items or ():
        label = _model_label(item.label)
        if not label or item.source in ("bench example", "template"):
            continue
        x1, y1, x2, y2 = item.box
        if not (0.20 <= item.confidence <= 1 and x2 > x1 and y2 > y1 and all(map(math.isfinite, item.box))):
            continue
        result.append(replace(item, label=label))
    return result


def _contested(item, observations, requested, minimum=.30):
    for other in observations:
        if other.label in requested or other.confidence < minimum:
            continue
        if not any(item.label in group and other.label in group for group in _CONFLICTS):
            continue
        if intersection_over_union(item.box, other.box) < .45:
            continue
        # A faint alternative on a strong detection does not overrule that detector.
        support = max((d.confidence for d in observations if d.label in requested
                       and intersection_over_union(item.box, d.box) >= .45), default=0.0)
        if other.confidence >= support - .04:
            return True
    return False


def _credible_hint(item, other_model, requested):
    # A lone faint label is poor evidence for either answer. An independent strong
    # conflicting object at the same position explains away a weak target label.
    if item.confidence < .30:
        return any(d.label in requested and intersection_over_union(d.box, item.box) >= .45
                   for d in other_model)
    return item.confidence >= .45 or not _contested(item, other_model, requested, minimum=.55)


def _aligned_evidence(a, b, parent):
    overlap = intersection_over_union(a.box, b.box)
    if overlap < .45:
        return False
    if a.label == parent:
        return b.confidence >= .60 or a.confidence >= .30 and b.confidence >= .45
    if a.confidence >= .30 and b.confidence >= .35:
        return True
    # A modest first-model score can still support the second model when both
    # name the same class and delineate almost the same object independently.
    return (a.label == b.label and b.label not in {"cell phone", "scissors"}
            and overlap >= .75 and a.confidence >= .25 and b.confidence >= .39)


def _barrel_inside(anchor_box, full_box):
    """Match a substantial central part of a slender object to its full extent."""
    x1, y1, x2, y2 = full_box
    ax1, ay1, ax2, ay2 = anchor_box
    if y2 - y1 > x2 - x1:
        x1, y1, x2, y2 = y1, x1, y2, x2
        ax1, ay1, ax2, ay2 = ay1, ax1, ay2, ax2
    length, thickness = x2 - x1, y2 - y1
    span, width = ax2 - ax1, ay2 - ay1
    overlap = max(0, min(ax2, x2) - max(ax1, x1)) * max(0, min(ay2, y2) - max(ay1, y1))
    return (length >= 4 * thickness and span >= 3 * width and .25 * length <= span <= .85 * length
            and .25 <= ((ax1 + ax2) / 2 - x1) / length <= .75
            and abs((ay1 + ay2 - y1 - y2) / 2) <= .28 * thickness
            and overlap >= .90 * span * width)


def _barrel_match(first, second, requested):
    """Require a typed YOLO barrel, a whole grounded object, and a clear subtype margin."""
    matches = []
    for whole in second:
        if whole.label not in requested & _WRITING or whole.confidence < .35:
            continue
        anchors = [a for a in first if a.label == whole.label and a.confidence >= .25
                   and _barrel_inside(a.box, whole.box)]
        if not anchors:
            continue
        rivals = _WRITING_COMPETITORS - {whole.label, "writing tool"}
        ambiguous = any(b.label in rivals and b.confidence > whole.confidence - .10
                        and intersection_over_union(whole.box, b.box) >= .60 for b in second)
        # A competing full-size box, or a tool/wire covering the barrel, vetoes the claim.
        contradicted = any(a.label in rivals and a.confidence >= .30
                           and (intersection_over_union(whole.box, a.box) >= .70
                                or a.label not in _WRITING and any(
                                    intersection_over_union(anchor.box, a.box) >= .45 for anchor in anchors))
                           for a in first)
        if not ambiguous and not contradicted:
            matches.append(replace(whole, confidence=min(whole.confidence, max(a.confidence for a in anchors)),
                                   source="grounded outline and YOLO barrel"))
    return max(matches, key=lambda d: d.confidence, default=None)


@dataclass(frozen=True)
class PresenceResult:
    state: str
    message: str
    match: Detection | None = None


class PresenceTracker:
    """Call update once per newly inferred frame, in original image coordinates."""

    def __init__(self, target):
        if target not in TARGETS:
            raise ValueError(f"Unsupported desk target: {target}")
        self.target = target
        self.requested = {"writing tool": _WRITING, "toy": {"toy", "doll"}}.get(target, {target})
        display = "computer mouse" if target == "mouse" else target
        self.name = display if target in {"scissors", "wires"} else f"a {display}"
        self._previous = None
        self._streak = self._paired = self._empty = self._samples = 0

    def update(self, yolo_detections, dino_detections):
        """Use None for an unavailable model and [] for a completed empty inference."""
        first = _observations(yolo_detections)
        second = _observations(dino_detections)
        self._samples += 1
        left = [d for d in first if d.label in self.requested]
        right = [d for d in second if d.label in self.requested]
        # A broad toy/pouch box can corroborate the extent, while the second model must
        # actually identify the subtype. A phone-sized patch on a whole case cannot qualify.
        parent = {"doll": "toy", "pencil case": "pouch"}.get(self.target)
        extents = [d for d in first if d.label == parent]
        pairs = [(a, b) for a in left + extents for b in right
                 if _aligned_evidence(a, b, parent)
                 and not _contested(b, first, self.requested | ({parent} if parent else set()))
                 and not _contested(b, second, self.requested)]
        candidate = None
        if pairs:
            a, b = max(pairs, key=lambda pair: min(d.confidence for d in pair))
            # Keep the box from the grounded detector. A partial example cannot become an object box.
            label = a.label if a.label == b.label else self.target
            candidate = replace(b, label=label, confidence=min(a.confidence, b.confidence), source="two detectors")
        elif self.requested & _WRITING:
            candidate = _barrel_match(first, second, self.requested)
        if candidate is None and yolo_detections is not None and not left:
            # Allow a strong, repeated grounded sighting for everyday objects when YOLO is silent.
            strong = [d for d in right if d.confidence >= _SOLO_THRESHOLD.get(d.label, .60)
                      and not _contested(d, first, self.requested, minimum=.45)
                      and not _contested(d, second, self.requested)]
            if strong:
                candidate = max(strong, key=lambda d: d.confidence)

        if candidate is not None:
            self._empty = 0
            stable = (self._previous is not None and self._previous.label == candidate.label
                      and intersection_over_union(self._previous.box, candidate.box) >= .30)
            self._streak = self._streak + 1 if stable else 1
            self._paired = (self._paired + 1 if stable else 1) if pairs else 0
            self._previous = candidate
            if self._paired >= 3 or self._streak >= 4:
                self._samples = 0
                return PresenceResult("detected", f"Yes, I can see {self.name}.", candidate)
            return self._pending()

        self._previous, self._paired, self._streak = None, 0, 0
        if (yolo_detections is None or dino_detections is None
                or any(_credible_hint(d, second, self.requested) for d in left)
                or any(_credible_hint(d, first, self.requested) for d in right)):
            self._empty = 0
            return PresenceResult("unsure", f"I can't confirm {self.name} in this view.")
        self._empty += 1
        if self._empty < 3:
            return self._pending()
        self._samples = 0
        return PresenceResult("not_seen", f"I don't see {self.name} in this view.")

    def _pending(self):
        if self._samples <= 3:
            return PresenceResult("checking", f"Checking for {self.name}...")
        return PresenceResult("unsure", f"I can't confirm {self.name} in this view.")
