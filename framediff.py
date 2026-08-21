from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Every detector here reduces two grayscale frames to one changed-pixel mask.
# The blur radius, the 25-level cut and the dilation were calibrated against this
# camera for motion, so the view checks inherit that calibration rather than
# growing a second set of magic numbers.
BLUR_KERNEL = (21, 21)
DIFF_THRESHOLD = 25
DILATE_ITERATIONS = 2

# The camera burns a date/time string into the top-left corner. Motion diffs
# against a running average, so only the digit that just ticked differs and the
# blob is far too small to clear any sane threshold. View matching diffs against
# a baseline frame that can be hours old, where every digit differs at once.
# Measured on a real frame from this camera, that produces a 0.418% blob, the
# same order as the 0.5% a real cat has to clear. Blanking the band in both
# images removes the whole failure mode instead of hiding it under a threshold.
OVERLAY_ROWS = 40


@dataclass(frozen=True)
class Change:
    """How big the largest single changed region is, and where it sits."""

    area_fraction: float
    bbox: tuple[int, int, int, int]


def prepare(frame: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), BLUR_KERNEL, 0)


def mask_overlay(gray: np.ndarray) -> np.ndarray:
    masked = gray.copy()
    masked[:OVERLAY_ROWS] = 0
    return masked


def changed_mask(gray: np.ndarray, reference: np.ndarray) -> np.ndarray:
    delta = cv2.absdiff(gray, reference)
    thresholded = cv2.threshold(delta, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)[1]
    return cv2.dilate(thresholded, None, iterations=DILATE_ITERATIONS)


def largest_change(gray: np.ndarray, reference: np.ndarray) -> Change | None:
    """The biggest single connected difference, for localised change.

    One object arriving, leaving or moving is one blob, so this is the right
    question to ask about a cat and it is what MOTION_AREA_FRACTION was
    calibrated against. It is the wrong question to ask about the camera itself
    moving; see `changed_fraction`.
    """
    contours, _ = cv2.findContours(
        changed_mask(gray, reference), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    height, width = gray.shape
    x, y, w, h = cv2.boundingRect(largest)
    return Change(
        area_fraction=cv2.contourArea(largest) / (height * width),
        bbox=(int(x), int(y), int(w), int(h)),
    )


def changed_fraction(gray: np.ndarray, reference: np.ndarray) -> float:
    """How much of the frame changed in total, however scattered it is.

    When the camera itself moves, the whole scene lands somewhere new and the
    difference covers most of the frame. It does not arrive as one blob, though:
    the enclosure's shelves and mullions cut it into many contours, and which of
    them happens to be biggest depends on what the new view is pointed at. That
    makes `largest_change` an unstable measure of a reposition, and this a stable
    one. Measured 2026-08-21 on this camera, over six real one-tap repositions,
    `largest_change` spans 13.7% to 71.9% while this spans 38.6% to 67.2%; the
    13.7% case was a real reposition that any threshold above it would miss.
    """
    mask = changed_mask(gray, reference)
    return float(np.count_nonzero(mask)) / mask.size
