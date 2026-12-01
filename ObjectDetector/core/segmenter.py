"""Click-point -> bounding box via classical segmentation (no trained models).

Cascade: GrabCut seeded around the click, then flood-fill on a smoothed
copy, then a fixed-size box so a click always yields a usable tracker init.
"""

from __future__ import annotations

import cv2
import numpy as np

BBox = tuple[int, int, int, int]  # x, y, w, h

MIN_BOX_SIZE = 12
MAX_FRAME_FRACTION = 0.80
FALLBACK_BOX_SIZE = 80
GRABCUT_ITERATIONS = 3
# GrabCut init rectangle spans this fraction of the smaller ROI dimension.
INIT_RECT_FRACTION = 0.5
# Segmentation runs on a crop around the click (this fraction of the smaller
# frame dimension per side), downscaled so its larger side is at most this
# many pixels. Cost is then independent of frame resolution: ~50 ms instead
# of ~1.6 s on 1080p.
ROI_HALF_FRACTION = 0.25
ROI_MAX_SIDE = 320


def bbox_from_click(frame_bgr: np.ndarray, x: int, y: int) -> BBox:
    """Return a bounding box (x, y, w, h) around the object at pixel (x, y)."""
    h, w = frame_bgr.shape[:2]
    x = int(np.clip(x, 0, w - 1))
    y = int(np.clip(y, 0, h - 1))

    roi, (ox, oy), scale = _roi_around(frame_bgr, x, y)
    lx = int(np.clip((x - ox) * scale, 0, roi.shape[1] - 1))
    ly = int(np.clip((y - oy) * scale, 0, roi.shape[0] - 1))

    box = _grabcut_bbox(roi, lx, ly)
    if box is None:
        box = _floodfill_bbox(roi, lx, ly)
    if box is None:
        return _fixed_bbox(frame_bgr, x, y)

    bx, by, bw, bh = box
    full = (int(bx / scale) + ox, int(by / scale) + oy,
            max(MIN_BOX_SIZE, int(bw / scale)), max(MIN_BOX_SIZE, int(bh / scale)))
    return _pad(full, w, h)


def _roi_around(frame: np.ndarray, x: int, y: int):
    """Crop around the click and downscale; returns (roi, (ox, oy), scale)
    where full_coord = roi_coord / scale + offset."""
    h, w = frame.shape[:2]
    half = max(FALLBACK_BOX_SIZE, int(min(h, w) * ROI_HALF_FRACTION))
    x0, y0 = max(0, x - half), max(0, y - half)
    x1, y1 = min(w, x + half), min(h, y + half)
    roi = frame[y0:y1, x0:x1]
    scale = min(1.0, ROI_MAX_SIDE / max(roi.shape[0], roi.shape[1]))
    if scale < 1.0:
        roi = cv2.resize(roi, (0, 0), fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA)
    return roi, (x0, y0), scale


def _pad(box: BBox, frame_w: int, frame_h: int, fraction: float = 0.10) -> BBox:
    """Expand the box slightly — seeded segmentation tends to under-cover
    object boundaries, and trackers behave better with full coverage."""
    bx, by, bw, bh = box
    dx, dy = int(bw * fraction), int(bh * fraction)
    x0, y0 = max(0, bx - dx), max(0, by - dy)
    x1, y1 = min(frame_w, bx + bw + dx), min(frame_h, by + bh + dy)
    return (x0, y0, x1 - x0, y1 - y0)


def _grabcut_bbox(frame: np.ndarray, x: int, y: int) -> BBox | None:
    h, w = frame.shape[:2]
    half = max(MIN_BOX_SIZE, int(min(h, w) * INIT_RECT_FRACTION / 2))
    x0, y0 = max(0, x - half), max(0, y - half)
    x1, y1 = min(w - 1, x + half), min(h - 1, y + half)
    rect = (x0, y0, x1 - x0, y1 - y0)
    if rect[2] < MIN_BOX_SIZE or rect[3] < MIN_BOX_SIZE:
        return None

    mask = np.full((h, w), cv2.GC_BGD, np.uint8)
    mask[y0:y1, x0:x1] = cv2.GC_PR_BGD
    # The clicked pixel and a small neighborhood are definitely foreground.
    seed = 3
    mask[max(0, y - seed):min(h, y + seed + 1),
         max(0, x - seed):min(w, x + seed + 1)] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(frame, mask, rect, bgd_model, fgd_model,
                    GRABCUT_ITERATIONS, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0)
    fg = fg.astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    component = _component_containing(fg, x, y)
    if component is None:
        return None
    box = _validate(component, frame.shape, x, y)
    # GrabCut filling nearly the whole init window usually means it failed
    # to separate the object from the background.
    if box and box[2] >= rect[2] - 2 and box[3] >= rect[3] - 2:
        return None
    return box


def _floodfill_bbox(frame: np.ndarray, x: int, y: int) -> BBox | None:
    smooth = cv2.bilateralFilter(frame, d=7, sigmaColor=50, sigmaSpace=50)
    h, w = smooth.shape[:2]
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    # Tolerance adapted to local contrast: flat regions grow with a tight
    # threshold, textured ones get more slack.
    patch = smooth[max(0, y - 8):y + 9, max(0, x - 8):x + 9]
    tol = int(np.clip(patch.std() * 2.5, 8, 40))
    try:
        cv2.floodFill(smooth, ff_mask, (x, y), 0,
                      (tol,) * 3, (tol,) * 3, flags)
    except cv2.error:
        return None
    region = ff_mask[1:-1, 1:-1]
    component = _component_containing(region, x, y)
    if component is None:
        return None
    return _validate(component, frame.shape, x, y)


def _fixed_bbox(frame: np.ndarray, x: int, y: int) -> BBox:
    h, w = frame.shape[:2]
    half = FALLBACK_BOX_SIZE // 2
    x0 = int(np.clip(x - half, 0, max(0, w - FALLBACK_BOX_SIZE)))
    y0 = int(np.clip(y - half, 0, max(0, h - FALLBACK_BOX_SIZE)))
    return (x0, y0, min(FALLBACK_BOX_SIZE, w), min(FALLBACK_BOX_SIZE, h))


def _component_containing(mask: np.ndarray, x: int, y: int) -> BBox | None:
    """Tight bbox of the connected component of `mask` that contains (x, y)."""
    if mask[y, x] == 0:
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    label = labels[y, x]
    if label == 0:
        return None
    bx, by, bw, bh = stats[label, cv2.CC_STAT_LEFT], stats[label, cv2.CC_STAT_TOP], \
        stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT]
    return (int(bx), int(by), int(bw), int(bh))


def _validate(box: BBox, frame_shape, x: int, y: int) -> BBox | None:
    h, w = frame_shape[:2]
    bx, by, bw, bh = box
    if bw < MIN_BOX_SIZE or bh < MIN_BOX_SIZE:
        return None
    if bw > w * MAX_FRAME_FRACTION or bh > h * MAX_FRAME_FRACTION:
        return None
    if not (bx <= x < bx + bw and by <= y < by + bh):
        return None
    return box
