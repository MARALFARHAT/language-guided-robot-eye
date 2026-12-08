"""Record camera evidence during a bounded, physical pan search."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import cv2
import numpy as np

from robot_eye import DEADBAND_PX, image_location
from verify_pan import save_clip


def scene_motion(first, second):
    """Estimate scene displacement at image center in 640-wide pixels, using static features."""
    orb = cv2.ORB_create(nfeatures=1000)
    a, da = orb.detectAndCompute(first, None)
    b, db = orb.detectAndCompute(second, None)
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .72*p[1].distance]
    if len(good) < 12:
        return None
    src = np.float32([a[m.queryIdx].pt for m in good])
    dst = np.float32([b[m.trainIdx].pt for m in good])
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    if matrix is None or mask is None:
        return None
    inliers = src[mask.ravel().astype(bool)]
    h, w = first.shape
    if len(inliers) < max(12, .48*len(good)) or np.ptp(inliers[:,0]) < w*.20 or np.ptp(inliers[:,1]) < h*.10:
        return None
    center = np.float64([w/2, h/2])
    dx, dy = matrix[:, :2] @ center + matrix[:, 2] - center
    return round(float(dx), 2), round(float(dy), 2), len(inliers)


class PanRecording:
    """The runner calls add after a fresh camera read and close when stopping. No serial I/O."""

    def __init__(self, directory, target):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if any(self.directory.iterdir()):
            raise FileExistsError(f"Choose an empty recording directory: {self.directory}")
        (self.directory / "views").mkdir()
        self.target = target
        self.active = True
        self.start = None
        self.utc = None
        self.index = 0
        self.acquired = None
        self.centered = None
        self.center_start = None
        self.center_samples = 0
        self.snapshots = 0
        self.anchor = None
        self.motion_counts = {"consistent": 0, "opposite": 0, "inconclusive": 0}
        self.clip = []
        self.rows = (self.directory/"frames.csv").open("x", encoding="utf-8", newline="")
        self.log = csv.writer(self.rows)
        self.log.writerow(["frame","elapsed_s","pan_before_deg","pan_after_deg","phase","fresh_answer",
                           "selected","location","x_error_at_640px","box_xyxy_px","settled"])
        self.motion_file = (self.directory/"scene-motion.csv").open("x", encoding="utf-8", newline="")
        self.motion = csv.writer(self.motion_file)
        self.motion.writerow(["previous_image","current_image","previous_pan","current_pan","delta_pan",
                              "scene_dx_at_640px","scene_dy_at_640px","feature_inliers","direction_check"])

    def _still(self, name, image):
        if not cv2.imwrite(str(self.directory / name), image):
            raise OSError(f"Could not save camera evidence {name}")

    def _settled_view(self, frame, pan):
        if self.snapshots >= 48 or (self.anchor is not None and self.anchor[0] == pan):
            return
        size = (640, round(frame.shape[0] * 640 / frame.shape[1]))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.snapshots += 1
        name = f"views/{self.snapshots:02d}-pan-{pan}.jpg"
        self._still(name, small)
        if self.anchor is not None:
            prior_pan, prior_name, prior_gray = self.anchor
            result = scene_motion(prior_gray, gray)
            dx, dy, n = result if result else ("","",0)
            direction = "inconclusive"
            if result and abs(dx) >= 3 and abs(dx) > abs(dy):
                direction = "consistent" if dx*(pan-prior_pan) > 0 else "opposite"
            self.motion_counts[direction] += 1
            self.motion.writerow([prior_name, name, prior_pan, pan, pan-prior_pan, dx, dy, n, direction])
            self.motion_file.flush()
        self.anchor = pan, name, gray

    def add(self, frame, rendered, pan_before, pan_after, phase, answer=None, *, settled=False, done=None):
        if not self.active:
            return
        now = time.monotonic()
        if self.start is None:
            self.start = now
            self.utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        elapsed = now - self.start
        self.index += 1
        match = answer.match if answer is not None else None
        xerr = None
        location = box = label = ""
        if match is not None:
            x1, _, x2, _ = match.box
            xerr = round(((x1 + x2)/2 - frame.shape[1]/2)*640/frame.shape[1], 2)
            location = image_location(match.box, frame.shape)
            box = " ".join(str(round(v)) for v in match.box)
            label = match.label
        state = answer.state if answer is not None else ""
        self.log.writerow([self.index, round(elapsed,3), pan_before, pan_after, phase, state,
                           label, location, xerr if xerr is not None else "", box, int(settled)])
        self.rows.flush()
        if settled:
            self._settled_view(frame, pan_before)
        proof = cv2.copyMakeBorder(rendered, 0, 30, 0, rendered.shape[1] % 2,
                                   cv2.BORDER_CONSTANT, value=(24,24,24))
        if proof.shape[0] % 2:
            proof = cv2.copyMakeBorder(proof, 0, 1, 0, 0, cv2.BORDER_CONSTANT, value=(24,24,24))
        caption = f"{elapsed:.1f}s   Pan command {pan_before} -> {pan_after} deg   {phase}"
        if xerr is not None:
            caption += f"   x error {xerr:+.0f} px (640-wide)"
        cv2.putText(proof, caption, (10,proof.shape[0]-9), cv2.FONT_HERSHEY_SIMPLEX, .48,
                    (235,235,235), 1, cv2.LINE_AA)
        if self.index == 1:
            self._still("before.jpg", proof)
            self._still("before-camera.jpg", frame)
        if match is not None and self.acquired is None:
            self.acquired = round(elapsed,3)
            self._still("acquired.jpg", proof)
            self._still("acquired-camera.jpg", frame)
        if xerr is not None and abs(xerr) <= DEADBAND_PX and pan_before == pan_after:
            self.center_samples += 1
            if self.center_start is None:
                self.center_start = now
            if self.centered is None and self.center_samples >= 3 and now-self.center_start >= .45:
                self.centered = round(elapsed,3)
                self._still("centered.jpg", proof)
                self._still("centered-camera.jpg", frame)
                if done is None:
                    done = "centered"
        elif answer is not None or pan_before != pan_after:
            self.center_start = None
            self.center_samples = 0
        if not self.clip or now-self.clip[-1][0] >= .12 or done or elapsed >= 160:
            ok, encoded = cv2.imencode(".jpg", proof, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if not ok:
                raise OSError("Cannot encode video frame")
            self.clip.append((now, encoded.tobytes()))
        if done or elapsed >= 160:
            self.close(done or "recording_timeout")

    def close(self, reason="window_closed"):
        if not self.active:
            return
        self.active = False
        self.rows.close()
        self.motion_file.close()
        elapsed = 0 if not self.clip else self.clip[-1][0]-self.clip[0][0]
        result = {"target":self.target, "started_utc":self.utc, "elapsed_s":round(elapsed,3),
                  "frames_logged":self.index, "video_samples":len(self.clip), "end_reason":reason,
                  "first_confirmed_s":self.acquired, "first_horizontal_hold_s":self.centered,
                  "scene_motion_direction":self.motion_counts}
        (self.directory/"result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        try:
            save_clip(self.directory/"demo.mp4", self.clip)
        finally:
            self.clip.clear()
