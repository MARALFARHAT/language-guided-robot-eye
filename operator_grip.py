"""Independent appearance checks for items the detector placed at a hand."""

from dataclasses import dataclass
from pathlib import Path
import site

import cv2

from operator_scene import PF_MODEL


_OPEN = ("an empty open human palm with outstretched fingers", "an empty hand waving without anything in it",
         "an open hand with nothing in the palm")
_HOLDING = ("someone holding a small object between their fingers", "an object resting in someone's hand",
            "fingers grasping an object")
_LABELS = {
    "computer mouse": ("a computer mouse", "a wireless optical mouse with a scroll wheel",
                       "the underside of a computer mouse with an optical sensor"),
    "remote control": ("a remote control with buttons",),
    "hand": ("bare fingers", "a person's hand or sleeve"),
    "background": ("the edge of a shelf", "a blurry patch of background"),
    "doll": ("a plastic toy doll",), "picture frame": ("a framed picture on a shelf",),
    "pencil case": ("a zippered fabric pencil case",), "phone": ("a cell phone",),
    "pen": ("a ballpoint pen",), "screwdriver": ("a screwdriver",),
}


@dataclass(frozen=True)
class GripEvidence:
    empty: bool
    names: tuple
    references: tuple


class GripVerifier:
    """Use local CLIP on distinct hand and object crops from one exposure."""

    def __init__(self, verifier):
        self.verifier = verifier
        self.text = {}
        self.references = {}
        self.loaded = False

    def _texts(self, prompts):
        import clip
        from torch.nn.functional import normalize
        missing = list(dict.fromkeys(p for p in prompts if p not in self.text))
        if missing:
            if len(self.text) + len(missing) > 500:
                self.text.clear()
                missing = list(dict.fromkeys(prompts))
            encoded = clip.tokenize(["a photo of " + p for p in missing], truncate=True).to(self.verifier.device)
            self.text.update(zip(missing, normalize(self.verifier.model.encode_text(encoded).float(), dim=-1)))
        return self.verifier.vision.torch.stack([self.text[p] for p in prompts])

    def _images(self, patches):
        from torch.nn.functional import normalize
        model = self.verifier
        batch = model.vision.torch.stack([model._prepare(p) for p in patches]).to(model.device)
        return normalize(model.model.encode_image(batch).float(), dim=-1)

    def _load_examples(self):
        # These are labeled crops from earlier, independent camera sessions.
        # An example can verify a grounded label; it cannot produce a box.
        base = Path(__file__).resolve().parent / "models" / "desk-examples"
        for path in sorted(base.glob("held-reference-*.jpg")):
            patch = cv2.imread(str(path))
            if patch is not None:
                label = path.stem.removeprefix("held-reference-").replace("-", " ")
                self.references[label] = self._images([patch])[0]
        self.loaded = True

    def prepare(self):
        """Load the shared visual verifier and reference crops without sampling the camera."""
        model = self.verifier
        if model.error:
            raise RuntimeError(model.error)
        if model.model is None:
            site.addsitedir(str(PF_MODEL.parent / "text" / "tokenizer"))
            model._load()
        if not self.loaded:
            with model.vision.torch.inference_mode():
                self._texts(_OPEN + _HOLDING + tuple(p for prompts in _LABELS.values() for p in prompts))
                self._load_examples()

    def check(self, frame, hand, candidates):
        model = self.verifier
        if model.error or not candidates:
            return None
        try:
            self.prepare()
            with model.vision.torch.inference_mode():
                def crop(box, padding):
                    x, y, r, b = map(int, box)
                    p = round(min(r-x, b-y) * padding)
                    return frame[max(0, y-p):b+p+1, max(0, x-p):r+p+1]
                features = self._images([crop(hand, .15), crop(hand, .4)]
                                        + [crop(d.box, .04) for d in candidates])
                posture = 100 * features[:2] @ self._texts(_OPEN + _HOLDING).T
                open_margin = (posture[:, :len(_OPEN)].amax(1) - posture[:, len(_OPEN):].amax(1)).min().item()
                labels = dict(_LABELS)
                for item in candidates:
                    labels.setdefault(item.label, (item.label,))
                prompts = [p for strings in labels.values() for p in strings]
                owners = [label for label, strings in labels.items() for _ in strings]
                scores = 100 * features[2:] @ self._texts(prompts).T
                winners = tuple(owners[i] for i in scores.argmax(1).tolist())
                example = []
                for d, feat in zip(candidates, features[2:]):
                    ref = self.references.get(d.label)
                    example.append(ref is not None and float(feat @ ref) >= .74)
                return GripEvidence(open_margin > 1.0, winners, tuple(example))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            model.error = str(exc)
            return None
