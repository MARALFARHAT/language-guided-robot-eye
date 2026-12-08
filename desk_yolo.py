"""Portable YOLOE detector for questions about objects on the seminar desk."""

from contextlib import chdir
from pathlib import Path
import site

import numpy as np
import torch
from ultralytics import YOLOE

from eye_logic import Detection


ASSETS = Path(__file__).resolve().parent / "models" / "text"
CHECKPOINT = ASSETS / "yoloe-11s-seg.pt"
CACHE = ASSETS / "desk-presence-embeddings.npz"
# UI names stay stable even when a more descriptive text prompt is useful.
PROMPTS = {
    "pencil": "pencil", "pen": "ballpoint pen", "retractable ballpoint pen": "retractable ballpoint pen",
    "marker": "marker pen",
    "highlighter": "highlighter pen", "pencil case": "zippered pencil case",
    "computer mouse": "computer mouse", "doll": "toy doll", "stuffed toy": "plush toy",
    "toy figurine": "toy figurine", "toy bear": "toy bear",
    "wires": "electrical wires", "scissors": "scissors", "screwdriver": "screwdriver",
    "cell phone": "smartphone", "black pouch": "black pouch", "cup": "cup",
    "eraser": "eraser", "ruler": "ruler", "book": "book", "notebook": "notebook",
    "stapler": "stapler", "wallet": "wallet",
}


def build_cache():
    """Recreate the bundled embeddings on a machine with the MobileCLIP encoder."""
    if not (ASSETS / "mobileclip_blt.ts").is_file():
        raise FileNotFoundError(ASSETS / "mobileclip_blt.ts")
    site.addsitedir(str(ASSETS / "tokenizer"))
    model = YOLOE(str(CHECKPOINT))
    with chdir(ASSETS):
        embeddings = model.get_text_pe(list(PROMPTS.values())).detach().cpu().numpy()
    np.savez_compressed(CACHE, labels=list(PROMPTS), prompts=list(PROMPTS.values()), embeddings=embeddings)


def load_desk_yolo():
    """Load the packaged vocabulary without downloading weights or running the text encoder."""
    model = YOLOE(str(CHECKPOINT))
    with np.load(CACHE, allow_pickle=False) as data:
        labels = data["labels"].tolist()
        embeddings = data["embeddings"]
        if (labels != list(PROMPTS) or data["prompts"].tolist() != list(PROMPTS.values())
                or embeddings.shape != (1, len(labels), 512)):
            raise ValueError(f"Desk labels and embeddings do not match: {CACHE}")
    model.set_classes(labels, torch.from_numpy(embeddings))
    return model


def predict_yolo(model, frame):
    """Return fresh image-space boxes. The presence verifier assesses their evidence."""
    result = model.predict(frame, imgsz=960, conf=.15, verbose=False)[0]
    detections = []
    for box, confidence, category in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                         result.boxes.cls.tolist()):
        label = result.names[int(category)]
        if label == "retractable ballpoint pen":
            label = "pen"
        detections.append(Detection(label, confidence, tuple(box), source="yoloe"))
    return detections


if __name__ == "__main__":
    build_cache()
