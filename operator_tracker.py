"""Image-space instance tracking with two-stage ByteTrack association and appearance re-ID.

Only measurements with current image support are exposed as visible tracks. Kalman
predictions guide association; a prediction alone is never drawn as a detection.
"""

from collections import deque
from dataclasses import dataclass, field, replace
from math import hypot, log

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from eye_logic import Detection, intersection_over_union


MAX_GAP = 8.0
FLOW_HORIZON = 1.2
HIGH_SCORE = 0.23
LOW_SCORE = 0.12


def _geometry(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=np.float64)


def _box(center):
    x, y, w, h = center[:4]
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def _clip(box, shape):
    if len(box) != 4 or not np.all(np.isfinite(box)):
        return None
    h, w = shape[:2]
    x1, y1, x2, y2 = np.clip(box, (0, 0, 0, 0), (w, h, w, h))
    return (float(x1), float(y1), float(x2), float(y2)) if x2 - x1 >= 4 and y2 - y1 >= 4 else None


class _Frame:
    def __init__(self, frame):
        self.shape = frame.shape
        self.scale = min(1.0, 720 / frame.shape[1])
        self.image = (
            cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            if self.scale < 1
            else frame
        )
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)

    def crop(self, box):
        x1, y1, x2, y2 = np.rint(np.array(box) * self.scale).astype(int)
        h, w = self.gray.shape
        x1, y1 = min(w - 1, max(0, x1)), min(h - 1, max(0, y1))
        return self.image[y1 : max(y1 + 1, y2), x1 : max(x1 + 1, x2)]


def _appearance(patch):
    # Center weighting reduces shelf/background contamination in loose detector boxes.
    small = cv2.resize(patch, (40, 40), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    mask = np.zeros((40, 40), np.uint8)
    cv2.ellipse(mask, (20, 20), (18, 18), 0, 0, 360, 255, -1)
    parts = []
    for channels, bins in [([0], [12]), ([1, 2], [12, 12])]:
        hist = cv2.calcHist([lab], channels, mask, bins, [0, 256] * len(channels)).ravel()
        hist = np.sqrt(hist / max(1.0, hist.sum()))
        parts.append(hist)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # Rotation-invariant local binary patterns distinguish different surface textures.
    center = gray[1:-1, 1:-1]
    comparisons = [
        (gray[1 + dy : 39 + dy, 1 + dx : 39 + dx] >= center).astype(np.int8)
        for dx, dy in ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
    ]
    signs = np.stack(comparisons)
    transitions = (signs != np.roll(signs, 1, axis=0)).sum(axis=0)
    codes = np.where(transitions <= 2, signs.sum(axis=0), 9)[mask[1:-1, 1:-1] != 0]
    texture = np.bincount(codes, minlength=10)
    parts.append(np.sqrt(texture / max(1, texture.sum())))
    return parts, cv2.mean(lab, mask=mask)[:3], float(gray.std())


def _appearance_cost(a, b):
    histogram = [0.5 * float(np.square(x - y).sum()) for x, y in zip(a[0], b[0])]
    color = np.linalg.norm(np.asarray(a[1]) - b[1]) / 100
    contrast = abs(a[2] - b[2]) / 65
    return min(
        1.0,
        0.23 * histogram[0]
        + 0.33 * histogram[1]
        + 0.12 * histogram[2]
        + 0.24 * color
        + 0.08 * contrast,
    )


def _narrow_reference(patch):
    if patch.shape[0] > patch.shape[1]:
        patch = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
    h, w = patch.shape[:2]
    if h < 6 or w < 3.5 * h or w < 36:
        return None
    return cv2.resize(patch, (144, max(8, round(144 * h / w))), interpolation=cv2.INTER_AREA)


def _matches_rotated(reference, patch):
    # A thin object rotated in-plane occupies a much squarer detector box.
    # Sample the strip inside that box and compare its actual color and pattern.
    h, w = reference.shape[:2]
    ch, cw = patch.shape[:2]
    angle = np.rad2deg(np.arctan2(max(0, ch * w - cw * h), max(0, cw * w - ch * h)))
    core = (slice(h // 5, h - h // 5), slice(w // 16, w - w // 16))
    ref = reference[core]
    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    if gray.std() < 6:
        return False
    desc = _appearance(ref)
    for direction in (angle, -angle, 180 + angle, 180 - angle):
        for offset in (0, -4, 4):
            theta = direction + offset
            radians = np.deg2rad(theta)
            c, s = abs(np.cos(radians)), abs(np.sin(radians))
            scale = min(cw / (w * c + h * s), ch / (w * s + h * c))
            transform = cv2.getRotationMatrix2D((w / 2, h / 2), theta, scale)
            transform[:, 2] += ((cw - w) / 2, (ch - h) / 2)
            sample = cv2.warpAffine(
                patch, transform, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            )[core]
            current = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
            if current.std() >= 6:
                correlation = cv2.matchTemplate(current, gray, cv2.TM_CCOEFF_NORMED)[0, 0]
                if correlation >= 0.58 and _appearance_cost(desc, _appearance(sample)) < 0.06:
                    return True
    return False


def _flow_box(prev, curr, box):
    if prev.gray.shape != curr.gray.shape:
        return None
    x1, y1, x2, y2 = np.rint(np.array(box) * prev.scale).astype(int)
    patch = prev.gray[y1:y2, x1:x2]
    if min(patch.shape, default=0) < 4:
        return None
    corners = cv2.goodFeaturesToTrack(patch, maxCorners=48, qualityLevel=0.012, minDistance=3)
    if corners is None or len(corners) < 4:
        return None
    src = corners + np.float32([x1, y1])
    opts = dict(winSize=(21, 21), maxLevel=3)
    dst, good, _ = cv2.calcOpticalFlowPyrLK(prev.gray, curr.gray, src, None, **opts)
    if dst is None:
        return None
    rev, good2, _ = cv2.calcOpticalFlowPyrLK(curr.gray, prev.gray, dst, None, **opts)
    if rev is None:
        return None
    keep = (
        (good.ravel() != 0) & (good2.ravel() != 0) & (np.linalg.norm(src - rev, axis=2).ravel() < 1.7)
    )
    if keep.sum() < max(4, len(src) * 0.30):
        return None
    mat, inliers = cv2.estimateAffinePartial2D(
        src[keep], dst[keep], method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=250
    )
    # A few stationary background corners can survive both flow directions when
    # a thin object disappears. Check support against the original feature set.
    if mat is None or inliers.sum() < max(4, len(src) * 0.50, keep.sum() * 0.58):
        return None
    points = src[keep].reshape(-1, 2)[inliers.ravel() != 0]
    spread = np.ptp(points, axis=0)
    if max(spread[0] / (x2 - x1), spread[1] / (y2 - y1)) < 0.34:
        return None
    scale = hypot(mat[0, 0], mat[0, 1])
    if not 0.72 < scale < 1.4:
        return None
    corners = np.float32([[[x1, y1], [x1, y2], [x2, y1], [x2, y2]]])
    warped = cv2.transform(corners, mat)[0] / curr.scale
    return _clip((*warped.min(axis=0), *warped.max(axis=0)), curr.shape)


def _measured_box(prev, curr, box):
    moved = _flow_box(prev, curr, box)
    if moved is not None:
        return moved
    # Stable texture on a stationary object also provides a current observation.
    if prev.gray.shape != curr.gray.shape:
        return None
    old_patch, new_patch = prev.crop(box), curr.crop(box)
    if old_patch.shape != new_patch.shape or cv2.cvtColor(old_patch, cv2.COLOR_BGR2GRAY).std() < 6:
        return None
    if cv2.norm(old_patch, new_patch, cv2.NORM_L1) / old_patch.size <= 3.5:
        return box
    return None


def reproject_detections(source, latest, detections, intermediate=()):
    """Transport delayed xyxy measurements through real image correspondences."""
    if source is latest or not detections:
        return list(detections)
    if source.shape[:2] != latest.shape[:2]:
        return []
    prev = _Frame(source)
    current = [
        (item, box, _appearance(prev.crop(box)))
        for item in detections
        if (box := _clip(item.box, source.shape)) is not None
    ]
    for image in (*intermediate, latest):
        curr = _Frame(image)
        remaining = []
        for item, box, appearance in current:
            moved = _measured_box(prev, curr, box)
            if (
                moved is not None
                and _appearance_cost(appearance, _appearance(curr.crop(moved))) <= 0.32
            ):
                remaining.append((item, moved, appearance))
        prev, current = curr, remaining
        if not current:
            break
    return [replace(item, box=tuple(box)) for item, box, _ in current]


class _Filter:
    """Constant-velocity Kalman filter in center, width, height and their derivatives."""

    def __init__(self, box, stamp):
        self.mean = np.r_[_geometry(box), np.zeros(4)]
        self.cov = np.diag([12.0**2] * 4 + [120.0**2] * 4)
        self.stamp = stamp

    def predict(self, stamp):
        dt = max(0.0, min(1.0, stamp - self.stamp))
        transition = np.eye(8)
        transition[:4, 4:] = np.eye(4) * dt
        return transition @ self.mean, transition @ self.cov @ transition.T + np.diag(
            [9.0 * dt] * 4 + [300.0 * dt] * 4
        )

    def update(self, box, stamp):
        mean, cov = self.predict(stamp)
        gain = np.linalg.solve(cov[:4, :4] + np.eye(4) * 16.0, cov[:4, :].copy()).T
        self.mean = mean + gain @ (_geometry(box) - mean[:4])
        self.cov = cov - gain @ cov[:4, :]
        self.stamp = stamp


@dataclass(frozen=True)
class TrackView:
    id: int
    label: str
    box: tuple
    confidence: float
    velocity: tuple
    trail: tuple
    last_seen: float
    last_detected: float | None
    source: str


@dataclass
class _Track:
    id: int
    label: str
    box: tuple
    confidence: float
    last_seen: float
    last_detected: float | None
    source: str
    motion: _Filter
    descriptors: deque
    trail: deque = field(default_factory=lambda: deque(maxlen=28))
    manual: bool = False
    template: object = None
    narrow_reference: object = None

    def view(self):
        return TrackView(
            self.id,
            self.label,
            tuple(self.box),
            self.confidence,
            tuple(self.motion.mean[4:6]),
            tuple(self.trail),
            self.last_seen,
            self.last_detected,
            self.source,
        )


class ObjectTracker:
    """ByteTrack-style high/low association with clock-aware motion and appearance recovery."""

    def __init__(self):
        self._next = 1
        self.flow_horizon = FLOW_HORIZON
        self.reset()

    def set_detector_interval(self, seconds):
        """Allow measured optical flow to bridge one variable detector interval plus jitter."""
        if np.isfinite(seconds) and seconds > 0:
            self.flow_horizon = min(8.0, max(FLOW_HORIZON, 1.8 * seconds + 0.3))

    def reset(self):
        self._tracks = {}
        self._live = set()
        self._last = None
        self._stamp = None
        self.locked_id = None
        self._last_template_search = None

    @property
    def visible(self):
        return [self._tracks[i].view() for i in sorted(self._live)]

    def get(self, track_id):
        tr = self._tracks.get(track_id)
        return tr.view() if tr else None

    def lock(self, track_id):
        if track_id not in self._live:
            return False
        self.locked_id = track_id
        tr = self._tracks[track_id]
        if tr.narrow_reference is None and self._last is not None:
            tr.narrow_reference = _narrow_reference(self._last.crop(tr.box))
        return True

    def _new(self, scene, item, stamp, manual=False):
        tr = _Track(
            self._next,
            item.label,
            item.box,
            item.confidence,
            stamp,
            None if manual else stamp,
            "roi" if manual else "detector",
            _Filter(item.box, stamp),
            deque([_appearance(scene.crop(item.box))], maxlen=4),
            manual=manual,
        )
        tr.trail.append(tuple(_geometry(item.box)[:2]))
        if manual:
            tr.template = scene.crop(item.box).copy()
        self._tracks[tr.id] = tr
        self._next += 1
        return tr

    def lock_roi(self, frame, box, stamp, label="selected region"):
        clipped = _clip(box, frame.shape)
        if clipped is None:
            raise ValueError("Select a larger region inside the image.")
        scene = _Frame(frame)
        # GUI selection carries the timestamp of the exact image the user saw.
        if self._stamp is not None and stamp < self._stamp:
            projected = _measured_box(scene, self._last, clipped)
            if (
                projected is None
                or _appearance_cost(
                    _appearance(scene.crop(clipped)), _appearance(self._last.crop(projected))
                )
                > 0.24
            ):
                raise ValueError("The selected region moved out of view. Drag again on the live image.")
            clipped, scene, stamp = projected, self._last, self._stamp
        elif self._stamp is not None and stamp > self._stamp:
            self.follow_frame(frame, stamp)
        ranked = [(intersection_over_union(v.box, clipped), v.id) for v in self.visible]
        if ranked and max(ranked)[0] >= 0.50:
            self.lock(max(ranked)[1])
            return self.locked_id
        tr = self._new(scene, Detection(label, 0.0, clipped), stamp, manual=True)
        self._live.add(tr.id)
        self._last, self._stamp, self.locked_id = scene, stamp, tr.id
        return tr.id

    def _correct(self, tr, box, stamp, source):
        if stamp - tr.last_seen > 1.2:
            # A path through an unobserved interval cannot be reconstructed.
            tr.trail.clear()
            tr.motion = _Filter(box, stamp)
        center = tuple(_geometry(box)[:2])
        if not tr.trail or hypot(center[0] - tr.trail[-1][0], center[1] - tr.trail[-1][1]) >= 1:
            tr.trail.append(center)
        tr.motion.update(box, stamp)
        tr.box, tr.last_seen, tr.source = box, stamp, source

    def _associate(self, rows, cols, candidates, stamp, low, scene):
        if not rows or not cols:
            return []
        costs = np.full((len(rows), len(cols)), 10.0)
        for i, tr in enumerate(rows):
            prediction = _box(tr.motion.predict(stamp)[0])
            unique_return = (
                not low and tr.id == self.locked_id and tr.id not in self._live
                and tr.narrow_reference is not None
                and sum(other.label == tr.label for other in rows) == 1
                and sum(candidates[k][0].label == tr.label for k in cols) == 1
            )
            for j, index in enumerate(cols):
                d, desc = candidates[index]
                if tr.label != d.label and not (tr.manual and tr.label == "selected region"):
                    continue
                prior, cur = _geometry(tr.box), _geometry(d.box)
                area_ratio = (cur[2] * cur[3]) / (prior[2] * prior[3])
                overlap = max(
                    intersection_over_union(prediction, d.box), intersection_over_union(tr.box, d.box)
                )
                appearance = min(_appearance_cost(desc, a) for a in tr.descriptors)
                gap = stamp - tr.last_seen
                similar_length = 0.55 < hypot(*cur[2:]) / hypot(*prior[2:]) < 1.8
                rotated_return = (
                    unique_return and similar_length and gap >= 0.25 and d.confidence >= 0.32
                    and (appearance > 0.075 or not 0.26 < area_ratio < 3.8)
                    and _matches_rotated(tr.narrow_reference, scene.crop(d.box))
                )
                if rotated_return:
                    appearance = min(appearance, 0.055)
                elif not 0.26 < area_ratio < 3.8:
                    continue
                displacement = hypot(cur[0] - prior[0], cur[1] - prior[1]) / max(
                    16, hypot(prior[2], prior[3])
                )
                strong_reentry = tr.id not in self._live and gap >= 0.25 and appearance < 0.06
                if gap > MAX_GAP and (appearance > 0.075 or low):
                    continue
                if (
                    appearance > 0.47
                    or (low and (overlap < 0.17 or gap > self.flow_horizon))
                    or (
                        overlap < 0.06
                        and (
                            appearance > 0.19 or (displacement > 2.2 + gap * 3.0 and not strong_reentry)
                        )
                    )
                ):
                    continue
                if overlap < 0.06 and tr.id not in self._live and appearance > 0.13:
                    continue
                costs[i, j] = (
                    0.49 * appearance
                    + 0.32 * (1 - overlap)
                    + 0.14 * min(1.0, displacement / 2)
                    + 0.05 * min(1.0, abs(log(area_ratio)))
                )
        # At a crossing or return, ambiguous observations cannot identify an individual.
        rr, cc = linear_sum_assignment(costs)
        matches = []
        for i, j in zip(rr, cc):
            score = costs[i, j]
            if score >= 1:
                continue
            margin = 0.035 if rows[i].id in self._live else 0.075
            column = np.delete(costs[:, j], i)
            row = np.delete(costs[i, :], j)
            if np.any(column < score + margin) or np.any(row < score + margin):
                continue
            matches.append((rows[i], cols[j]))
        return matches

    def _manual_match(self, tr, scene):
        template = tr.template
        gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        if gray.std() < 8 or min(gray.shape) < 6:
            return None
        h, w = gray.shape
        if h > scene.gray.shape[0] or w > scene.gray.shape[1]:
            return None
        scores = cv2.matchTemplate(scene.gray, gray, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv2.minMaxLoc(scores)
        if peak < 0.83:
            return None
        scores[max(0, y - h // 2) : y + h // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1] = -1
        if peak - float(scores.max()) < 0.07:
            return None
        box = _clip(np.array((x, y, x + w, y + h)) / scene.scale, scene.shape)
        return (
            box
            if box and _appearance_cost(tr.descriptors[0], _appearance(scene.crop(box))) < 0.16
            else None
        )

    def _flow(self, tr, scene):
        if self._last is None:
            return None
        box = _measured_box(self._last, scene, tr.box)
        if box is not None:
            desc = _appearance(scene.crop(box))
            cost = min(_appearance_cost(a, desc) for a in tr.descriptors)
            if cost <= 0.24:
                return box
        return None

    def _expire(self, stamp):
        for ident in list(self._tracks):
            if stamp - self._tracks[ident].last_seen > MAX_GAP:
                self._live.discard(ident)
                if ident != self.locked_id:
                    del self._tracks[ident]

    def update(self, frame, detections, stamp):
        if self._stamp is not None and stamp < self._stamp:
            return self.visible
        scene = _Frame(frame)
        self._expire(stamp)
        candidates = []
        for item in detections:
            box = _clip(item.box, frame.shape)
            if box and np.isfinite(item.confidence) and item.confidence >= LOW_SCORE:
                candidates.append((replace(item, box=box), _appearance(scene.crop(box))))
        high = [i for i, (d, _) in enumerate(candidates) if d.confidence >= HIGH_SCORE]
        low = [i for i, (d, _) in enumerate(candidates) if d.confidence < HIGH_SCORE]
        tracks = list(self._tracks.values())
        pairs = self._associate(tracks, high, candidates, stamp, False, scene)
        active = {tr.id for tr, _ in pairs}
        pairs += self._associate(
            [tr for tr in tracks if tr.id in self._live - active], low, candidates, stamp, True, scene
        )
        found = set()
        for tr, index in pairs:
            item, desc = candidates[index]
            self._correct(tr, item.box, stamp, "detector")
            tr.label, tr.confidence, tr.last_detected = item.label, float(item.confidence), stamp
            tr.descriptors.append(desc)
            found.add(tr.id)
        used = {i for _, i in pairs}
        for i in high:
            if i not in used:
                found.add(self._new(scene, candidates[i][0], stamp).id)
        self._bridge(scene, stamp, found)
        self._live, self._last, self._stamp = found, scene, stamp
        return self.visible

    def _bridge(self, scene, stamp, found):
        measured = list(found)
        for ident in self._live - found:
            tr = self._tracks[ident]
            if not tr.manual and stamp - tr.last_detected > self.flow_horizon:
                continue
            box = self._flow(tr, scene)
            if box:
                if any(
                    self._tracks[k].label == tr.label
                    and intersection_over_union(box, self._tracks[k].box) > 0.45
                    for k in measured
                ):
                    continue
                self._correct(tr, box, stamp, "flow")
                found.add(ident)
        manual = self._tracks.get(self.locked_id)
        if manual and manual.manual and manual.id not in found:
            if self._last_template_search is None or stamp - self._last_template_search >= 0.20:
                self._last_template_search = stamp
                box = self._manual_match(manual, scene)
                if box:
                    self._correct(manual, box, stamp, "roi")
                    found.add(manual.id)

    def follow_frame(self, frame, stamp):
        """Refresh visible objects by optical flow between detector samples."""
        if self._stamp is not None and stamp <= self._stamp:
            return self.visible
        scene = _Frame(frame)
        self._expire(stamp)
        found = set()
        self._bridge(scene, stamp, found)
        self._live, self._last, self._stamp = found, scene, stamp
        return self.visible
