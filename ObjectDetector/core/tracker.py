"""Multi-object wrapper around OpenCV's classical online trackers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import count

import cv2
import numpy as np

BBox = tuple[int, int, int, int]

# Correlation trackers can report success indefinitely after pinning a departed
# target's box to the image boundary. Once a box reaches an edge while moving
# outward, allow a few updates for partial visibility and then retire it if it
# remains pinned there.
EDGE_EXIT_GRACE_FRAMES = 10
EDGE_MARGIN_FRACTION = 0.08
EDGE_MOTION_FRACTION = 0.02

# OpenCV's trackers expose only a success flag, and can call a nearby object a
# success after an occlusion. Validate their proposed box independently and
# allow only a short run of questionable updates before dropping the track.
DRIFT_GRACE_FRAMES = 4
MAX_APPEARANCE_DISTANCE = 0.68
MAX_JUMP_BOX_LENGTHS = 1.5

# Distinct overlay colors (BGR), cycled per tracked object.
COLORS: list[tuple[int, int, int]] = [
    (80, 200, 120),   # green
    (255, 170, 60),   # blue-ish
    (60, 130, 255),   # orange
    (200, 100, 255),  # pink
    (90, 220, 220),   # yellow
    (230, 90, 150),   # purple
]

def _create(algorithm: str):
    legacy = getattr(cv2, "legacy", None)
    factories = {
        "CSRT": getattr(legacy, "TrackerCSRT_create", None) or getattr(cv2, "TrackerCSRT_create", None),
        "KCF": getattr(legacy, "TrackerKCF_create", None) or getattr(cv2, "TrackerKCF_create", None),
        "MOSSE": getattr(legacy, "TrackerMOSSE_create", None),
    }
    factory = factories.get(algorithm)
    if factory is None:
        raise RuntimeError(f"Tracker algorithm {algorithm!r} is not available in this OpenCV build")
    return factory()


def _probe(algorithm: str) -> bool:
    """True if the algorithm can actually track (some builds ship broken ones;
    e.g. legacy MOSSE in opencv-contrib 5.0.0 always fails update())."""
    try:
        img = np.zeros((64, 64, 3), np.uint8)
        cv2.rectangle(img, (20, 20), (44, 44), (255, 255, 255), -1)
        t = _create(algorithm)
        t.init(img, (16, 16, 32, 32))
        ok, _ = t.update(img)
        return bool(ok)
    except (RuntimeError, cv2.error):
        return False


ALGORITHMS: tuple[str, ...] = tuple(
    a for a in ("CSRT", "KCF", "MOSSE") if _probe(a)
)


@dataclass
class TrackedObject:
    id: int
    bbox: BBox
    color: tuple[int, int, int]
    lost: bool = False
    _cv_tracker: object = field(default=None, repr=False)
    _edge_exit_frames: int = field(default=0, repr=False)
    _appearance: np.ndarray | None = field(default=None, repr=False, compare=False)
    _drift_frames: int = field(default=0, repr=False)


class MultiTracker:
    """Tracks several independently clicked objects through a video."""

    def __init__(self, algorithm: str = "CSRT"):
        self.algorithm = algorithm
        self.objects: list[TrackedObject] = []
        self._ids = count(1)

    def add(self, frame: np.ndarray, bbox: BBox) -> TrackedObject:
        tracker = _create(self.algorithm)
        tracker.init(frame, bbox)
        obj = TrackedObject(
            id=next(self._ids),
            bbox=bbox,
            color=COLORS[len(self.objects) % len(COLORS)],
            _cv_tracker=tracker,
            _appearance=_appearance_signature(frame, bbox),
        )
        self.objects.append(obj)
        return obj

    def update(self, frame: np.ndarray) -> None:
        frame_h, frame_w = frame.shape[:2]
        survivors: list[TrackedObject] = []
        for obj in self.objects:
            if obj.lost:
                continue
            ok, box = obj._cv_tracker.update(frame)
            if ok and box[2] > 0 and box[3] > 0:
                bbox = tuple(int(v) for v in box)
                if _intersects_frame(bbox, frame_w, frame_h):
                    appearance = _appearance_signature(frame, bbox)
                    appearance_ok = _appearance_matches(obj._appearance, appearance)
                    motion_ok = _motion_is_plausible(obj.bbox, bbox)
                    if not appearance_ok or not motion_ok:
                        obj._drift_frames += 1
                        if obj._drift_frames < DRIFT_GRACE_FRAMES:
                            survivors.append(obj)
                        continue

                    obj._drift_frames = 0
                    if _continues_edge_exit(
                        obj.bbox, bbox, frame_w, frame_h, obj._edge_exit_frames > 0
                    ):
                        obj._edge_exit_frames += 1
                    else:
                        obj._edge_exit_frames = 0
                    obj.bbox = bbox
                    if obj._edge_exit_frames < EDGE_EXIT_GRACE_FRAMES:
                        survivors.append(obj)

        # Failed tracks used to remain forever as a dashed box at their last
        # position. Remove them in-place so every holder of this list sees the
        # cleanup immediately. A track is also removed after its box has moved
        # completely beyond the frame.
        self.objects[:] = survivors

    def reinit_all(self, frame: np.ndarray) -> None:
        """Re-seed every non-lost tracker on `frame` (e.g. after a seek)."""
        for obj in self.objects:
            if not obj.lost:
                obj._cv_tracker = _create(self.algorithm)
                obj._cv_tracker.init(frame, obj.bbox)
                obj._edge_exit_frames = 0
                obj._drift_frames = 0

    def clear(self) -> None:
        self.objects.clear()

    @property
    def active_count(self) -> int:
        return sum(1 for o in self.objects if not o.lost)

    @property
    def lost_count(self) -> int:
        return sum(1 for o in self.objects if o.lost)


def _intersects_frame(box: BBox, frame_w: int, frame_h: int) -> bool:
    """Return whether any positive-area portion of ``box`` remains visible."""
    x, y, w, h = box
    return x < frame_w and y < frame_h and x + w > 0 and y + h > 0


def _appearance_signature(frame: np.ndarray, box: BBox) -> np.ndarray | None:
    """Brightness-tolerant hue/saturation histogram for a tracked region."""
    frame_h, frame_w = frame.shape[:2]
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame_w, x + w), min(frame_h, y + h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None

    # Ignore the padded outer rim, which usually contains more background than
    # object and makes the signature less useful near an occluder.
    inset_x = min((x1 - x0) // 5, max(0, (x1 - x0 - 4) // 2))
    inset_y = min((y1 - y0) // 5, max(0, (y1 - y0 - 4) // 2))
    crop = frame[y0 + inset_y:y1 - inset_y, x0 + inset_x:x1 - inset_x]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(histogram, histogram, alpha=1.0, norm_type=cv2.NORM_L1)
    return histogram


def _appearance_matches(
    reference: np.ndarray | None, candidate: np.ndarray | None
) -> bool:
    if reference is None or candidate is None:
        return True
    distance = cv2.compareHist(reference, candidate, cv2.HISTCMP_BHATTACHARYYA)
    return math.isfinite(distance) and distance <= MAX_APPEARANCE_DISTANCE


def _motion_is_plausible(previous: BBox, current: BBox) -> bool:
    """Reject the abrupt relocation typical of a tracker changing targets."""
    px, py, pw, ph = previous
    x, y, w, h = current
    dx = (x + w / 2) - (px + pw / 2)
    dy = (y + h / 2) - (py + ph / 2)
    max_jump = max(12.0, max(pw, ph, w, h) * MAX_JUMP_BOX_LENGTHS)
    return math.hypot(dx, dy) <= max_jump


def _continues_edge_exit(
    previous: BBox,
    current: BBox,
    frame_w: int,
    frame_h: int,
    exit_already_started: bool,
) -> bool:
    """Detect outward motion followed by a tracker becoming pinned to an edge."""
    px, py, pw, ph = previous
    x, y, w, h = current
    previous_cx, previous_cy = px + pw / 2, py + ph / 2
    current_cx, current_cy = x + w / 2, y + h / 2
    dx, dy = current_cx - previous_cx, current_cy - previous_cy

    edge_margin = max(2.0, min(w, h) * EDGE_MARGIN_FRACTION)
    motion_threshold = max(1.0, min(w, h) * EDGE_MOTION_FRACTION)
    at_left = x <= edge_margin
    at_right = x + w >= frame_w - edge_margin
    at_top = y <= edge_margin
    at_bottom = y + h >= frame_h - edge_margin

    moving_outward = (
        (at_left and dx < -motion_threshold)
        or (at_right and dx > motion_threshold)
        or (at_top and dy < -motion_threshold)
        or (at_bottom and dy > motion_threshold)
    )
    if moving_outward:
        return True

    # Continue an established exit while the tracker is effectively stationary
    # at that same boundary. Meaningful inward or along-edge motion cancels it.
    pinned = abs(dx) <= motion_threshold and abs(dy) <= motion_threshold
    still_at_edge = at_left or at_right or at_top or at_bottom
    return exit_already_started and still_at_edge and pinned
