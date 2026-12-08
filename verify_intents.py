"""Repeat the offline selection pilot on the labeled C270 cup scene."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import cv2

from robot_eye import choose_target, detect, load_detector, parse_args


CUP_LABELS = {"cup", "mug", "coffee mug", "coffee cup", "tea cup", "teacup", "paper cup", "insulated cup"}
CASES = (
    ("Find the cup", "cup family"),
    ("Find my mug", "cup family"),
    ("Find something I can drink from", "cup family"),
    ("I am thirsty", "cup family"),
    ("Find something I can sip from", "cup family"),
    ("Find the scissors", "NONE"),
    ("Find the keyboard", "NONE"),
    ("Find the banana", "NONE"),
    ("Find the book", "NONE"),
    ("Find the stapler", "NONE"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="The saved scene-reference.jpg supplied with the results.")
    parser.add_argument("--csv", type=Path, required=True, help="Path for the ten individual results.")
    parser.add_argument("--report", type=Path, required=True, help="Path for the Markdown results.")
    args = parser.parse_args()
    frame = cv2.imread(str(args.image))
    if frame is None:
        parser.error(f"Could not read image {args.image}")

    model = load_detector(parse_args(["--dry-run", "--detector", "yoloe", "--no-llm"]))
    vocabulary = set(model.names.values())
    detections = detect(model, frame, None)
    visible = sorted({item.label for item in detections})
    rows = []
    for request, expected in CASES:
        selected, mode = choose_target(request, visible, use_llm=False, vocabulary=vocabulary)
        correct = selected is None if expected == "NONE" else selected in CUP_LABELS
        rows.append(dict(request=request, expected=expected, selected=selected or "NONE",
                         selector=mode, correct=int(correct)))

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    correct = sum(row["correct"] for row in rows)
    positives = sum(row["correct"] for row in rows if row["expected"] == "cup family")
    negatives = sum(row["correct"] for row in rows if row["expected"] == "NONE")
    report = [
        "# Language selection on one recorded scene",
        "",
        f"The offline selector returned the expected answer for **{correct}/{len(rows)} requests**. "
        f"It selected the visible cup for {positives}/5 cup requests and left the target empty for "
        f"{negatives}/5 requests naming absent objects.",
        "",
        "The C270 frame shows one brown drinking cup on a shelf. The five negative controls name objects "
        "absent from the visible scene. The same image was used for every request. The expected result for "
        "each request was set before running inference.",
        "",
        f"YOLOE-11s prompt-free ran once on the image at a confidence threshold of 0.25. "
        f"The model exposes {len(model.names):,} class entries. The keyword selector received these "
        f"detector predictions: {', '.join(visible) or '(none)'}.",
        "",
        "| Request | Expected | Selected | Correct |",
        "| --- | --- | --- | --- |",
    ]
    report.extend(f"| {r['request']} | {r['expected']} | {r['selected']} | "
                  f"{'Yes' if r['correct'] else 'No'} |" for r in rows)
    report.extend([
        "",
        "This pilot measures five paraphrases and five absence checks in a single layout. "
        "Generalization to new objects, other layouts, and optional cloud language selection remains unmeasured.",
        "",
        f"Source image: `{args.image.name}`  ",
        f"SHA-256: `{sha256(args.image.read_bytes()).hexdigest()}`",
        "",
    ])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(report), encoding="utf-8")
    print(report[2])


if __name__ == "__main__":
    main()
