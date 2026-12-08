"""Source-pixel bounds of the live view. Recognition always gets the full frame."""

import math


def follow_crop(shape, box):
    """Keep full pan travel visible and center vertically within the available image."""
    h, w = shape[:2]
    full = (0, 0, w, h)
    if box is None or not all(math.isfinite(v) for v in box):
        return full
    _, top, _, bottom = box
    top, bottom = max(0, top), min(h, bottom)
    if h <= 0 or w <= 0 or top >= bottom:
        return full
    center = (top + bottom) / 2
    centered_height = 2 * min(center, h - center)
    # A low item can still sit at screen center with a narrower vertical strip.
    # Keep context around the entire item and avoid reducing it to a sliver.
    height = min(h, math.ceil(max(min(h * .60, centered_height), h * .28, bottom - top + h * .12)))
    start = min(h - height, max(0, round(center - height / 2)))
    return (0, start, w, start + height)


def centered_in_view(box, crop):
    """Both box-center coordinates must fall inside the displayed center tolerance."""
    if box is None or crop is None:
        return False
    left, top, right, bottom = crop
    x, y, r, b = box
    if right <= left or bottom <= top or r <= x or b <= y:
        return False
    # Horizontal tolerance matches the calibrated servo deadband at 640 px.
    return (abs((x + r - left - right) / 2) <= 18 / 640 * (right - left)
            and abs((y + b - top - bottom) / 2) <= .04 * (bottom - top))
