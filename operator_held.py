"""Identify an item in contact with a visible hand from the same camera exposure."""

from dataclasses import dataclass

from eye_logic import Detection, intersection_over_union
from operator_grip import GripVerifier


WRITING = {
    "ballpoint pen": "pen", "highlighter marker": "highlighter", "wooden pencil": "pencil",
    "mechanical pencil": "pencil", "computer mouse": "computer mouse", "screwdriver": "screwdriver",
    "hand": "hand",
}
OBJECTS = {
    **WRITING, "plastic toy doll": "doll", "zippered pencil case": "pencil case",
    "cell phone": "phone", "coffee mug": "cup", "bottle": "bottle", "glue stick": "glue stick",
    "pair of scissors": "scissors", "car key": "key", "eraser": "eraser", "book": "book",
    "small precision screwdriver": "screwdriver", "wrist": "arm", "fingers": "hand",
    "sleeve": "sleeve", "shirt": "clothing", "desk": "desk", "shelf": "shelf", "wall": "wall",
}
# The prompt-free pass supplies additional labels. Body parts, clothing and
# scene descriptions cannot identify an item someone is holding.
CONTEXT = {
    "hand", "arm", "finger", "fingers", "thumb", "nail", "fingernail", "palm", "face",
    "skin", "wrist", "person", "man", "woman", "hair", "head", "leg", "foot", "body",
    "sleeve", "clothing", "shirt", "sweatshirt", "hoodie", "jacket", "pants", "shorts",
    "selfie", "desk", "office desk", "shelf", "table", "wall", "floor", "room", "background",
    "studio shot", "close-up", "closeup", "stab",
}
KNOWN_CROP_LABELS = {"pen", "pencil", "computer mouse", "screwdriver", "pencil case", "doll", "scissors"}


@dataclass(frozen=True)
class HeldResult:
    state: str
    answer: str
    detections: tuple[Detection, ...] = ()


def _contact(object_box, hand):
    x, y, r, b = object_box
    hx, hy, hr, hb = hand
    common = max(0., min(r, hr) - max(x, hx)) * max(0., min(b, hb) - max(y, hy))
    obj_area, hand_area = (r-x)*(b-y), (hr-hx)*(hb-hy)
    if min(obj_area, hand_area) <= 0 or obj_area > 7 * hand_area:
        return False
    if common < .06 * hand_area and common < .68 * obj_area:
        return False
    # Background beyond even the hand's enclosing box is never held evidence.
    return common >= .075 * min(obj_area, hand_area) and intersection_over_union(object_box, hand) < .75


def _object_region(shape, hand):
    h, w = shape[:2]
    x, y, r, b = hand
    pad = max(2.8 * max(r-x, b-y), .34 * min(w, h))
    return max(0, int(x-pad)), max(0, int(y-pad)), min(w, int(r+pad)), min(h, int(b+pad))


def _best_agreement(item, other, minimum_iou=.40):
    return max((d.confidence for d in other if d.label == item.label
                and intersection_over_union(d.box, item.box) >= minimum_iou), default=0.)


class HeldObjectRecognizer:
    def __init__(self, engine, grip_verifier=None):
        self.engine = engine
        self.grip = grip_verifier or GripVerifier(engine.scene.tool_verifier)

    def identify(self, bgr, hands):
        if not hands:
            # A mouse or mug can hide most of the palm from the fast hand
            # detector. A separate cropped-finger cue supports the weaker
            # "hand" proposals, without interpreting an arm or sleeve as a hand.
            anatomy = self.engine.scene._named(bgr, {
                "human hand": "hand", "hand holding an object": "grip", "fingertips": "fingers",
            })
            hands = []
            for palm in sorted(anatomy, key=lambda d: d.confidence, reverse=True):
                if palm.label not in {"hand", "grip"} or palm.confidence < .33:
                    continue
                supported = any(d.label == "fingers" and _contact(d.box, palm.box) for d in anatomy)
                if (palm.confidence >= .42 or supported) and not _best_agreement(palm, hands):
                    hands.append(palm)
        if not hands:
            return HeldResult("no_hand", "Show your hand and the object together.")
        confirmed = []
        for hand in hands[:2]:
            confirmed.extend(self._identify_at_hand(bgr, hand.box))
        confirmed.sort(key=lambda obj: obj.confidence, reverse=True)
        labels = {obj.label for obj in confirmed}
        if len(labels) > 1:
            return HeldResult("ambiguous", "I see more than one possible item. Show one at a time.")
        if not confirmed:
            return HeldResult("uncertain", "I see your hand. I can't tell what you're holding yet.")
        item = confirmed[0]
        article = "an" if item.label[:1].lower() in "aeiou" else "a"
        name = "scissors" if item.label == "scissors" else f"{article} {item.label}"
        return HeldResult("detected", f"You're holding {name}.", (item,))

    def _identify_at_hand(self, image, hand):
        scene = self.engine.scene
        left, top, right, bottom = region = _object_region(image.shape, hand)
        if right <= left or bottom <= top:
            return []
        proposals = []
        terms = dict(OBJECTS)
        for item in scene._proposals(image[top:bottom, left:right]):
            if item.label in CONTEXT:
                continue
            x, y, r, b = item.box
            moved = Detection(terms.get(item.label, item.label), item.confidence,
                              (x+left, y+top, r+left, b+top), item.source)
            if _contact(moved.box, hand) and len(proposals) < 6:
                proposals.append(moved)
                terms[item.label] = moved.label
        local = [d for d in scene._named(image, terms, region)
                 if d.label not in CONTEXT and _contact(d.box, hand)]
        full = [d for d in scene._named(image, WRITING)
                if d.label not in CONTEXT and _contact(d.box, hand)]
        # The pale demo mouse partly merges with fingers under the room
        # lighting. Give it a direct comparison against an arm and a sleeve.
        # A separate color-independent query and crop appearance still verify it.
        mouse_terms = {"hand": "hand", "white computer mouse": "computer mouse", "arm": "arm",
                       "sleeve": "sleeve", "background": "background"}
        mouse = [d for d in scene._named(image, mouse_terms)
                 if d.label == "computer mouse" and _contact(d.box, hand)]
        # A narrow shaft and a pen can exchange labels across prompts. Ground
        # both names before consulting the independent appearance check.
        shortlist = local + full + proposals + mouse
        targeted = []
        if any(d.label in ("pen", "screwdriver", "pencil", "highlighter") for d in shortlist):
            for name in ("pen", "screwdriver"):
                targeted.extend(d for d in self.engine.detect(image, name, recovery=True)
                                if _contact(d.box, hand))
        if any(d.label == "computer mouse" for d in shortlist):
            targeted.extend(d for d in self.engine.detect(image, "computer mouse", recovery=True)
                            if _contact(d.box, hand))
        groups = (local, full, targeted, proposals, mouse)
        candidates = []
        for group in groups:
            for item in group:
                other = max((_best_agreement(item, peers) for peers in groups if peers is not group), default=0.)
                if (other >= .25 or (group is local and item.confidence >= .57)
                        or (group is mouse and item.confidence >= .30)):
                    candidates.append(item)
        candidates.sort(key=lambda obj: obj.confidence, reverse=True)
        unique = []
        for item in candidates:
            if not _best_agreement(item, unique):
                unique.append(item)
        if not unique:
            return []
        evidence = self.grip.check(image, hand, unique)
        if evidence and evidence.empty:
            return []
        # The existing independent CLIP verifier can distinguish a fingertip
        # or a sleeve from a computer mouse and a precision driver from a pen.
        verify = [d for d in unique if d.label in KNOWN_CROP_LABELS]
        verdicts = scene.tool_verifier.classify(image, verify)
        confirmed = []
        references = []
        for i, item in enumerate(unique):
            if evidence and evidence.references[i] and evidence.names[i] not in {"hand", "background"}:
                references.append(item)
                confirmed.append(item)
                continue
            if item.label in KNOWN_CROP_LABELS and verdicts is not None:
                label, margin = verdicts[verify.index(item)]
                if label != item.label:
                    x, y, r, b = item.box
                    narrow = max(r-x, b-y) >= 2.4 * min(r-x, b-y)
                    consistent_pen = (item.label == "pen" and narrow and label == "background" and margin < 1.0
                                      and _best_agreement(item, full) >= .25
                                      and _best_agreement(item, targeted) >= .27)
                    if not consistent_pen:
                        continue
            elif evidence and evidence.names[i] != item.label:
                continue
            elif _best_agreement(item, proposals) < .45 and _best_agreement(item, full) < .32:
                # An arbitrary new noun must independently localize to the same item.
                if item.label in KNOWN_CROP_LABELS or item.confidence < .57:
                    continue
                if not _best_agreement(item, self.engine.detect(image, item.label), .5):
                    continue
            confirmed.append(item)
        if references:
            # Two names for one physical box are a classification disagreement.
            # A previously verified appearance can settle it. Distinct supported
            # objects still compete and can produce an ambiguous answer.
            confirmed = [d for d in confirmed if d in references or not any(
                intersection_over_union(d.box, ref.box) >= .35 for ref in references)]
        return confirmed
