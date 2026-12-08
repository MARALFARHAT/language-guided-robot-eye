"""Unprompted scene discovery and named hand-tool grounding in camera pixels."""

from pathlib import Path
import os
import site

import cv2
import numpy as np

from eye_logic import Detection, intersection_over_union
from desk_grounded import LAPTOP_ROOT


PF_MODEL = Path(__file__).resolve().parent / "models" / "yoloe-11s-seg-pf.pt"

# The prompt-free model proposes additional names from its built-in vocabulary.
# These descriptions also let the grounding model disambiguate small bench items.
DESK = {
    "toy figurine": "doll",
    "toy bear": "doll",
    "doll": "doll",
    "ballpoint pen": "pen",
    "wooden pencil": "pencil",
    "zippered pencil case": "pencil case",
    "soft fabric zippered pouch": "pencil case",
    "computer mouse": "computer mouse",
    "shelf": "shelf",
    "wooden shelf": "shelf",
    "block of wood": "wood block",
    "desk": "desk",
    "book": "book",
    "cup": "cup",
    "jumper wires": "wires",
    "plastic parts tray": "parts tray",
    "plastic organizer box": "parts tray",
    "remote control": "remote control",
    "screwdriver": "screwdriver",
    "pliers": "pliers",
    "scissors": "scissors",
}
TOOLS = {
    name: name for name in (
        "screwdriver", "pliers", "wire cutters", "wrench", "hammer", "scissors",
        "soldering iron", "hex key", "tape measure", "ruler", "multimeter", "drill",
        "tweezers", "clamp", "calipers", "utility knife", "wire stripper",
    )
}
TOOL_GROUPS = {"tools", "tool", "hand tools", "hand tool"}
SHELF_TERMS = {
    "white bookcase": "shelf", "shelf": "shelf", "shelving unit": "shelf",
    "wall": "wall", "desk": "desk", "box": "box", "pencil case": "pencil case",
    "electronic component tray": "parts tray", "wooden board": "wood board",
    "book": "book", "cup": "cup",
}
ROOM_TERMS = {
    "open shelving unit": "shelf", "white shelf": "shelf", "bookcase": "shelf",
    "travel mug": "travel mug", "insulated tumbler with handle and straw": "travel mug",
    "figurine": "doll", "doll in a dress": "doll", "wall": "wall",
    "hair": "hair", "table": "desk", "basket": "basket",
    "drinking glass": "cup", "plain handleless cup": "cup",
}
WIDE_DESK = {
    "book spines": "book", "books": "books", "ring binder": "binder", "magazine": "magazine",
    "handwritten notes": "notes", "picture frame": "picture frame", "compact digital camera": "camera",
    "figurine in a dress": "doll", "doll": "doll", "ballpoint pen": "pen",
    "wireless mouse": "computer mouse", "zippered pouch": "pencil case", "storage box": "storage box",
    "bottle of glue": "bottle", "figurine": "doll", "shelf": "shelf", "wall": "wall", "table": "desk",
}
WIDE_OBJECTS = {
    name:name for name in ("book", "magazine", "picture frame", "camera", "wall calendar", "shelf",
        "computer mouse", "ballpoint pen", "toy figurine", "doll", "zippered pencil case", "small box",
        "notebook", "handbag", "glue bottle", "stack of books", "storage box", "desk", "wall", "cup",
        "headphones", "charger", "pencil", "scissors", "screwdriver", "computer keyboard", "laptop",
        "chair", "blanket", "pillow", "table leg")
}
WIDE_OBJECTS.update({"ballpoint pen":"pen", "toy figurine":"doll", "zippered pencil case":"pencil case",
                     "small box":"storage box", "glue bottle":"bottle", "stack of books":"books"})
WIDE_ROOM = {"digital camera":"camera", "framed photo":"picture frame", "a row of upright books":"books",
             "bookshelf":"shelf", "book spine":"book", "binder":"binder", "pen":"pen", "pencil":"pencil",
             "cardboard box":"storage box", "duvet":"blanket", "folded blanket":"blanket", "pillow":"pillow",
             "wall":"wall", "toy figurine":"doll"}
TOOL_DISTRACTORS = {"ballpoint pen": "pen", "pencil": "pencil", "doll": "doll",
                    "jumper wires": "wires", "zippered pencil case": "pencil case"}
TOOL_ALIASES = {"spanner": "wrench", "allen key": "hex key", "measuring tape": "tape measure",
                "screw driver": "screwdriver", "wire cutter": "wire cutters", "power drill": "drill"}
TOOL_TERMS = {
    **TOOLS, **TOOL_DISTRACTORS, "small precision screwdriver": "screwdriver",
    "pair of scissors": "scissors", "pair of pliers": "pliers", "electrical cable": "wires",
    "plastic pin header": "connector", "fingers": "hand",
}
TOOL_CROPS = {
    **TOOLS, "a Phillips screwdriver with a handle and a metal shaft": "screwdriver",
    "a small precision screwdriver held in a hand": "screwdriver",
    "ballpoint pen": "pen", "mechanical pencil": "pencil", "plastic toy figurine": "doll",
    "loose electronics jumper wire with connector ends": "wires",
    "a single thin wire with a black plastic connector tip": "wires",
    "a jumper lead connected to a female pin socket": "wires",
    "an insulated strand of electrical wire": "wires",
    "tangled electrical wires and cables": "wires", "pin header connector strip": "connector",
    "plastic storage box": "parts tray", "plastic servo motor": "servo",
    "zippered pencil case": "pencil case", "computer mouse": "computer mouse",
    "fingers or hand": "hand", "unclear patch of a workbench": "background",
}


def is_tool(label):
    name = str(label).lower().strip()
    return TOOL_ALIASES.get(name, name) in TOOLS


def _nms(items):
    kept = []
    for item in sorted(items, key=lambda d: d.confidence, reverse=True):
        if not any(intersection_over_union(item.box, other.box) > .46 for other in kept):
            kept.append(item)
    return kept


class ToolVerifier:
    """Independently discriminate candidate crops from wires, pens and other bench parts."""

    def __init__(self, vision):
        self.vision = vision
        self.model = None
        self.error = ""
        self.case_text = None

    def _prepare(self, patch):
        from PIL import Image
        height, width = patch.shape[:2]
        edge = max(height, width)
        dx, dy = edge-width, edge-height
        square = cv2.copyMakeBorder(patch, dy//2, dy-dy//2, dx//2, dx-dx//2,
                                    cv2.BORDER_CONSTANT, value=(128,128,128))
        return self.transform(Image.fromarray(cv2.cvtColor(square, cv2.COLOR_BGR2RGB)))

    def _load(self):
        import clip
        from torch.nn.functional import normalize
        portable = PF_MODEL.parent / "ViT-B-16.pt"
        path = Path(os.environ.get("ROBOT_EYE_CLIP") or (
            portable if portable.is_file() else LAPTOP_ROOT / "ViT-B-16.pt"
        ))
        self.device = self.vision.device if self.vision.device in {"cuda", "mps"} else "cpu"
        model, self.transform = clip.load(str(path), device=self.device)
        with self.vision.torch.inference_mode():
            text = clip.tokenize([f"a photo of {term}" for term in TOOL_CROPS]).to(self.device)
            self.text_features = normalize(model.encode_text(text).float(), dim=-1)
            self.driver_example = None
            example = PF_MODEL.parent / "desk-examples" / "bench-screwdriver.jpg"
            if example.is_file():
                patch = cv2.imread(str(example))
                if patch is not None:
                    reference = self._prepare(patch)[None].to(self.device)
                    self.driver_example = normalize(model.encode_image(reference).float(), dim=-1)
        self.model = model

    def case_margins(self, frame, items):
        """Compare the visible crop with pencil-case and look-alike descriptions."""
        if self.error or not items:
            return None
        from torch.nn.functional import normalize
        try:
            if self.model is None:
                site.addsitedir(str(PF_MODEL.parent / "text" / "tokenizer"))
                self._load()
            import clip
            positive = ("a zippered pencil case", "a pencil pouch for pens and stationery",
                        "a soft fabric zippered pouch", "a hard shell pencil case",
                        "a vinyl or mesh zipper bag for pencils")
            negative = ("a plain wooden storage box with a metal clasp", "a jewelry box with a lid",
                        "a stack of notebooks or books", "a camera with a dangling strap",
                        "a hand or person", "a shirt or sleeve", "a shelf or table",
                        "a computer mouse", "a reflection or motion blur")
            with self.vision.torch.inference_mode():
                if self.case_text is None:
                    prompts = clip.tokenize(["a photo of " + term for term in positive + negative]).to(self.device)
                    self.case_text = normalize(self.model.encode_text(prompts).float(), dim=-1)
                patches = []
                for item in items:
                    x, y, r, b = map(int, item.box)
                    pad = round(.1 * min(r-x, b-y))
                    patch = frame[max(0,y-pad):b+pad, max(0,x-pad):r+pad]
                    patches.append(self._prepare(patch))
                batch = self.vision.torch.stack(patches).to(self.device)
                features = normalize(self.model.encode_image(batch).float(), dim=-1)
                scores = 100 * features @ self.case_text.T
                return (scores[:, :len(positive)].amax(1) - scores[:, len(positive):].amax(1)).cpu().tolist()
        except (RuntimeError, OSError, ValueError, ImportError) as exc:
            self.error = str(exc)
            return None

    def classify(self, frame, items):
        if self.error or not items:
            return None
        from torch.nn.functional import normalize
        try:
            if self.model is None:
                site.addsitedir(str(PF_MODEL.parent / "text" / "tokenizer"))
                self._load()
            images = []
            height, width = frame.shape[:2]
            for item in items:
                x1, y1, x2, y2 = item.box
                # The tight crop preserves fine detail; context separates a wire tip from a tool handle.
                for padding in (.10, .42):
                    pad = max(3, round(padding * min(x2-x1, y2-y1)))
                    patch = frame[max(0,int(y1)-pad):min(height,int(y2)+pad+1),
                                  max(0,int(x1)-pad):min(width,int(x2)+pad+1)]
                    images.append(self._prepare(patch))
            with self.vision.torch.inference_mode():
                tensor = self.vision.torch.stack(images).to(self.device)
                features = normalize(self.model.encode_image(tensor).float(), dim=-1)
                views = features.reshape(len(items), 2, -1)
                similarities = (100 * views.mean(1) @ self.text_features.T).cpu().numpy()
                driver_scores = ((views[:,0] @ self.driver_example.T).flatten().cpu().tolist()
                                 if self.driver_example is not None else [0.] * len(items))
            results = []
            for item, row, reference_score in zip(items, similarities, driver_scores):
                unique = {}
                for name, score in zip(TOOL_CROPS.values(), row):
                    unique[name] = max(float(score), unique.get(name, -float("inf")))
                ranked = sorted(unique.items(), key=lambda pair: pair[1], reverse=True)
                if item.label == "screwdriver" and reference_score >= .88:
                    results.append(("screwdriver", 100 * (reference_score - .85)))
                else:
                    results.append((ranked[0][0], ranked[0][1]-ranked[1][1]))
            return results
        except (RuntimeError, OSError, ValueError, ImportError) as exc:
            self.error = str(exc)
            return None


class SceneDetector:
    """Ground desk descriptions first, then verify novel prompt-free proposals."""

    def __init__(self, vision):
        self.vision = vision
        self.yolo = None
        self.yolo_error = ""
        self.tool_verifier = ToolVerifier(vision)
        self.wide_step = 0
        self.wide_reference = None
        self.wide_confirmed = []

    def _proposals(self, frame):
        if self.yolo_error:
            return []
        try:
            if self.yolo is None:
                from ultralytics import YOLOE
                if not PF_MODEL.is_file():
                    raise FileNotFoundError(PF_MODEL)
                self.yolo = YOLOE(str(PF_MODEL))
            device = self.vision.device if self.vision.device in {"cuda", "mps"} else "cpu"
            result = self.yolo.predict(frame, device=device, imgsz=640, conf=.38, max_det=16, verbose=False)[0]
        except (OSError, RuntimeError, ImportError, ValueError) as exc:
            self.yolo_error = str(exc)
            self.yolo = None
            return []
        return [Detection(result.names[int(c)].lower(), float(s), tuple(map(float, b)), "yoloe")
                for c, s, b in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist())]

    def _named(self, frame, terms, region=None):
        height, width = frame.shape[:2]
        left, top, right, bottom = region or (0, 0, width, height)
        rgb = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2RGB)
        caption, spans = self.vision._caption(tuple(terms))
        scores, boxes = self.vision._predict(rgb, caption, spans)
        keys = tuple(terms)
        found = []
        for i in np.flatnonzero(scores.max(1) >= .24):
            best = int(scores[i].argmax())
            key = keys[best]
            confidence = float(scores[i, best])
            cx, cy, w, h = boxes[i]
            x1, y1, x2, y2 = np.clip((cx-w/2, cy-h/2, cx+w/2, cy+h/2), 0, 1)
            if ((left and x1 < .014) or (top and y1 < .014) or (right < width and x2 > .986)
                    or (bottom < height and y2 > .986)):
                continue
            crop_width, crop_height = right-left, bottom-top
            box = (float(left+x1*crop_width), float(top+y1*crop_height),
                   float(left+x2*crop_width), float(top+y2*crop_height))
            if min(box[2]-box[0], box[3]-box[1]) >= 5:
                found.append(Detection(terms[key], confidence, box, "grounding dino"))
        return found

    def _wide(self, frame, recognized, proposals, grounded):
        height, width = frame.shape[:2]
        step = self.wide_step % 6
        self.wide_step += 1
        thumbnail = cv2.resize(frame, (96,72), interpolation=cv2.INTER_AREA)
        stable = self.wide_reference is not None and float(
            cv2.absdiff(thumbnail,self.wide_reference).mean()) < 8
        if not stable:
            step = 0
            self.wide_step = 1
        region = None
        if step:
            # One native-resolution tile per pass; full, center, then all four corners.
            x, y = ((.5,.5),(0,0),(1,0),(0,1),(1,1))[step-1]
            rw, rh = round(.60 * width), round(.60 * height)
            left, top = round(x*(width-rw)), round(y*(height-rh))
            region = (left, top, left+rw, top+rh)
        desk_items = {"doll", "pen", "computer mouse", "pencil case", "shelf"}
        desk_view = any(d.label in desk_items and d.confidence >= .35 for d in recognized)
        overview = self._named(frame, WIDE_DESK if desk_view else WIDE_ROOM)
        details = self._named(frame, WIDE_OBJECTS, region)
        overview_ids = {id(item) for item in overview}
        for item in overview + details:
            if item.label == "wall" or item.confidence < .30:
                continue
            x1,y1,x2,y2 = item.box
            long_side, short_side = sorted((x2-x1, y2-y1), reverse=True)
            if item.label in {"pencil","pen"} and (long_side < .045*width or long_side < 2.4*short_side):
                continue
            if item.label == "books" and item.confidence >= .38:
                # Upright individual book detections define the extent of the group.
                # This avoids wrapping adjacent notes together with the book spines.
                spines = _nms(d for d in recognized if d.label == "book" and d.confidence >= .245
                              and d.box[2]-d.box[0] < .42*(d.box[3]-d.box[1])
                              and d.box[3]-d.box[1] > .55*(y2-y1)
                              and x1 <= (d.box[0]+d.box[2])/2 <= x2 and y1 <= (d.box[1]+d.box[3])/2 <= y2)
                if len(spines) >= 2:
                    bounds = (min(d.box[0] for d in spines), min(d.box[1] for d in spines),
                              max(d.box[2] for d in spines), max(d.box[3] for d in spines))
                    grounded.append(Detection("books", item.confidence, bounds, item.source))
                continue
            other_passes = recognized + (details if id(item) in overview_ids else overview)
            peers = [other for other in other_passes if other.label == item.label
                     and intersection_over_union(item.box, other.box) >= .46]
            if item.label == "camera":
                # The strap can substantially enlarge a camera's full-scene box.
                peers += [other for other in other_passes if other.label == "camera"
                          and intersection_over_union(item.box,other.box) >= .22
                          and other.box[0]-8 <= (x1+x2)/2 <= other.box[2]+8
                          and other.box[1]-8 <= (y1+y2)/2 <= other.box[3]+8]
            support = max((other.confidence for other in peers), default=0.)
            model_support = any(
                (p.label == item.label or (item.label=="doll" and p.label in {"toy","stuffed toy","puppet"}))
                and p.confidence>=.50 and intersection_over_union(item.box,p.box)>=.46 for p in proposals
            )
            px, py = int(96*x1/width), int(72*y1/height)
            right, bottom = max(px+1, round(96*x2/width)), max(py+1,round(72*y2/height))
            previously_confirmed = stable and item.confidence >= .32 and any(
                d.label == item.label and intersection_over_union(item.box,d.box) >= .48
                for d in self.wide_confirmed
            ) and cv2.absdiff(thumbnail[py:bottom,px:right],self.wide_reference[py:bottom,px:right]).mean()<9
            # A full-frame object can be too small for the original desk caption.
            # Corroborated independent descriptions or a matching prompt-free proposal recover it.
            if not ((item.confidence >= .70 and support >= .25) or (support >= .30 and item.confidence >= .44)
                    or (item.label == "camera" and support >= .33 and item.confidence >= .41)
                    or previously_confirmed
                    or (model_support and item.confidence >= .34)):
                continue
            if item.label == "storage box":
                grounded[:] = [d for d in grounded if not (d.label=="parts tray"
                               and intersection_over_union(item.box,d.box) >= .60)]
            grounded.append(item)
        if step == 0:
            self.wide_reference = thumbnail
            self.wide_confirmed = _nms(grounded)
        return grounded

    def discover(self, frame):
        proposals = self._proposals(frame)
        recognized = self._named(frame, DESK)
        frame_area = frame.shape[0] * frame.shape[1]
        grounded = []
        possible_shelves = []
        for item in recognized:
            x1, y1, x2, y2 = item.box
            fraction = (x2-x1)*(y2-y1)/frame_area
            if item.label == "shelf" and fraction > .12 and item.confidence >= .25:
                possible_shelves.append(item)
            minimum = .54 if fraction < .008 else .45
            if item.label in {"shelf", "desk"} and fraction >= .10:
                minimum = .38
            if item.confidence >= minimum:
                grounded.append(item)
        if possible_shelves and not any(item.label == "shelf" for item in grounded):
            for item in self._named(frame, SHELF_TERMS):
                if item.label == "shelf" and item.confidence >= .32 and any(
                    intersection_over_union(item.box, first.box) >= .60 for first in possible_shelves
                ):
                    grounded.append(item)
        check_drinkware = any(item.label == "cup" and item.confidence >= .48 for item in grounded)
        if check_drinkware or not grounded:
            # The wide shelf view includes much more background than the close desk view.
            # Separate prompts avoid making a mug compete with every type of desk object.
            h, w = frame.shape[:2]
            if w > 960:
                resized = cv2.resize(frame, (960, round(960*h/w)), interpolation=cv2.INTER_AREA)
            else:
                resized = frame
            sy, sx = h/resized.shape[0], w/resized.shape[1]
            for detail in self._named(resized, ROOM_TERMS):
                if detail.label not in {"travel mug", "shelf", "doll", "basket"}:
                    continue
                x1,y1,x2,y2 = detail.box
                box = (x1*sx,y1*sy,x2*sx,y2*sy)
                if detail.label == "travel mug":
                    cup = max((item for item in recognized if item.label == "cup"
                               and intersection_over_union(item.box,box) >= .40),
                              key=lambda item:item.confidence, default=None)
                    if cup and cup.confidence >= .36 and detail.confidence >= .32:
                        grounded = [item for item in grounded if item != cup]
                        grounded.append(Detection("travel mug", cup.confidence, cup.box, cup.source))
                    elif detail.confidence >= .53:
                        grounded.append(Detection("travel mug", detail.confidence, box, detail.source))
                    continue
                if detail.label == "basket":
                    if detail.confidence >= .40:
                        grounded = [item for item in grounded if not (
                            item.label == "parts tray" and intersection_over_union(item.box,box) >= .65)]
                    continue
                agrees = any(item.label == detail.label and item.confidence >= .25
                             and intersection_over_union(item.box,box) >= .45 for item in recognized)
                if detail.confidence >= .52 or (detail.confidence >= .36 and agrees):
                    grounded.append(Detection(detail.label,detail.confidence,box,detail.source))
        wide = frame.shape[1] >= 800 and (frame.shape[0] >= 850 or
               (len(proposals) >= 6 and len(recognized) >= 10))
        if wide:
            grounded = self._wide(frame, recognized, proposals, grounded)
        grounded = _nms(grounded)
        novel = [p for p in proposals if p.confidence >= .58 and p.label not in DESK.values()
                 and (p.box[2]-p.box[0])*(p.box[3]-p.box[1]) < .70*frame_area
                 and p.label not in {"studio shot", "close-up", "closeup", "background"}
                 and not any(intersection_over_union(p.box, d.box) > .40 for d in grounded)]
        if novel:
            terms = {**DESK, "human hand": "hand", **{p.label:p.label for p in novel[:10]}}
            additional = [d for d in self._named(frame, terms) if d.confidence >= .55 and any(
                p.label == d.label and intersection_over_union(d.box,p.box) >= .45 for p in novel
            )]
            grounded.extend(d for d in _nms(additional) if not any(
                intersection_over_union(d.box, old.box) >= .40 for old in grounded
            ))
        return sorted(grounded, key=lambda d: d.confidence, reverse=True)[:16]

    def tools(self, frame, region=None, recovery=False):
        found = self._named(frame, TOOL_TERMS, region)
        candidates = _nms(item for item in found if is_tool(item.label) and item.confidence >= .24)[:12]
        confirmations = self.tool_verifier.classify(frame, candidates)
        if confirmations is None:
            return [item for item in candidates if item.confidence >= (.47 if recovery else .50)]
        return [item for item, (name, margin) in zip(candidates, confirmations)
                if name == item.label and margin >= (0.65 if recovery else 1.0)]
