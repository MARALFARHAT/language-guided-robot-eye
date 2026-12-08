"""Measure a cup-finding run on the real pan axis and save the camera evidence."""
import argparse
from bisect import bisect_right
from contextlib import closing
import csv
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np

import robot_eye as app
from eye_head import Head
from eye_logic import match_detection


INTENT = "find something I can drink from"
CUPS = frozenset({"cup", "coffee cup", "mug", "coffee mug", "teacup", "tea cup",
                 "paper cup", "insulated cup", "drinking glass", "wine glass"})
WINDOW = "Robot Eye - live pan verification"
FIELDS = ("trial", "elapsed_s", "pan_before_deg", "pan_command_deg", "label",
          "confidence", "error_x_px", "error_y_px", "aligned_x", "locked")


def observe(camera, model):
    ok, image = camera.read()
    if not ok or image is None:
        raise RuntimeError("C270 returned no frame")
    items = app.detect(model, image, None)
    return image, items


def save_clip(path, frames):
    if not frames:
        return
    fps = 15
    times = [stamp for stamp, _ in frames]
    count = max(1, round((times[-1] - times[0]) * fps) + 1)
    indices = [max(0, bisect_right(times, times[0] + n / fps) - 1) for n in range(count)]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate",
               str(fps), "-vcodec", "mjpeg", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            for n in indices:
                process.stdin.write(frames[n][1])
            process.stdin.close()
            if process.wait():
                raise RuntimeError("ffmpeg could not encode demo.mp4")
    else:
        first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (first.shape[1], first.shape[0]))
        if not writer.isOpened():
            raise RuntimeError("No MP4 encoder available")
        try:
            for n in indices:
                writer.write(cv2.imdecode(np.frombuffer(frames[n][1], np.uint8), cv2.IMREAD_COLOR))
        finally:
            writer.release()


def acquire(camera, model, vocab):
    deadline = time.monotonic() + 4
    prior = None
    streak = 0
    while True:
        image, items = observe(camera, model)
        candidate = next(iter(sorted((d for d in items if d.label in CUPS),
                                     key=lambda d: d.confidence, reverse=True)), None)
        if prior and match_detection(prior.label, items, prior.box, vocabulary=vocab):
            streak += 1
        else:
            streak = int(candidate is not None)
        prior = candidate
        if streak >= 3 or time.monotonic() >= deadline:
            return image, items, streak >= 3


def run_trial(number, head, camera, model, vocab, out, frame_log, recording):
    image, items, stable = acquire(camera, model, vocab)
    trial = app.start_trial(INTENT, items, False, head, vocab)
    reason = "no_visible_cup"
    aligned_since = None
    first_error = None
    last_match = trial.started
    aligned_frames = 0
    try:
        if not stable or trial.target not in CUPS:
            return reason
        while True:
            before, now = head.pan, time.monotonic()
            elapsed = now - trial.started
            match = trial.update(items, image.shape, now, head, pan_only=True)
            dx = dy = confidence = label = ""
            aligned = False
            if match:
                x1, y1, x2, y2 = match.box
                dx = round((x1 + x2 - image.shape[1]) / 2, 2)
                dy = round((y1 + y2 - image.shape[0]) / 2, 2)
                confidence, label = round(match.confidence, 4), match.label
                aligned = abs(dx) <= app.DEADBAND_PX
                last_match = now
                if first_error is None:
                    first_error = dx
            aligned_frames = aligned_frames + 1 if aligned else 0
            aligned_since = (now if aligned_since is None else aligned_since) if aligned else None
            locked = trial.lock_s is not None
            frame_log.writerow((number, round(elapsed, 4), before, head.pan, label,
                                confidence, dx, dy, int(aligned), int(locked)))
            state = "2D lock" if locked else ("Pan aligned" if aligned else "Tracking")
            app.draw(cv2, image, items, match, [f"Live C270 | YOLOE | trial {number} | pan {head.pan}",
                     INTENT, f"{state} | {label or 'cup missing'} | x {dx}  y {dy} px"])
            cv2.imshow(WINDOW, image)
            if number == 1:
                if not recording:
                    if not cv2.imwrite(str(out/"before.jpg"), image):
                        raise OSError("Could not write before.jpg")
                ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 87])
                if ok:
                    recording.append((now, jpg.tobytes()))
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                reason = "interrupted"
            elif locked and elapsed - trial.lock_s > .75:
                reason = "lock"
            elif aligned_since is not None and now - aligned_since >= 1.8 and aligned_frames >= 3:
                reason = "horizontal_only"
            elif now - last_match > 2:
                reason = "target_lost"
            elif match and elapsed > 1.6 and abs(head.pan-trial.start_pan) >= 12 and abs(dx) > 30 and abs(dx-first_error) < 7:
                reason = "no_motion"
            elif match and elapsed > 1 and abs(head.pan-trial.start_pan) >= 9 and abs(dx) > abs(first_error)+25:
                reason = "incorrect_direction"
            elif elapsed >= 9:
                reason = "travel_limit" if head.pan in head.pan_limits else "trial_timeout"
            else:
                image, items = observe(camera, model)
                continue
            if number == 1:
                if not cv2.imwrite(str(out/"after.jpg"), image):
                    raise OSError("Could not write after.jpg")
            return reason
    except BaseException:
        reason = "hardware_error"
        raise
    finally:
        app.write_trial(out/"trials_log.csv", trial, False, reason)
        print(f"Trial {number}: {reason}, lock_s={trial.lock_s}, pan={head.pan}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--camera", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, choices=range(1, 11), default=1)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if any((args.out/name).exists() for name in ("trials_log.csv","frames.csv","before.jpg","after.jpg","demo.mp4")):
        parser.error("Choose a fresh output directory for this run")
    options = app.parse_args(["--dry-run", "--detector", "yoloe", "--no-llm"])
    model = app.load_detector(options)
    vocab = frozenset(model.names.values())
    camera, _ = app.open_camera(cv2, args.camera)
    clip = []
    try:
        with (closing(Head(port=args.port, pan_limits=(80, 150), tilt_limits=(90, 90))) as head,
              (args.out/"frames.csv").open("x", newline="", encoding="utf-8") as stream):
            frame_log = csv.writer(stream)
            frame_log.writerow(FIELDS)
            head.center()
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            for i in range(1, args.trials + 1):
                reason = run_trial(i, head, camera, model, vocab, args.out, frame_log, clip)
                stream.flush()
                if reason not in ("lock", "horizontal_only") or i == args.trials:
                    break
                delta = -10 if i % 2 else 10
                if not head.pan_limits[0] <= head.pan + delta <= head.pan_limits[1]:
                    delta = -delta
                for _ in range(5):
                    head.angles(head.pan + delta//5, 90)
                    time.sleep(.12)
                time.sleep(.25)
    finally:
        camera.release()
        cv2.destroyAllWindows()
        save_clip(args.out/"demo.mp4", clip)


if __name__ == "__main__":
    main()
