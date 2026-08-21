from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Both detectors ask the same question of two grayscale frames: how big is the
# largest region that changed. Motion asks it of a running average of the recent
# past; occupancy asks it of a stored photo of the empty enclosure. The blur
# radius, the 25-level cut and the dilation were calibrated against this camera
# for motion, so occupancy inherits that calibration rather than growing a
# second set of magic numbers.
BLUR_KERNEL = (21, 21)
DIFF_THRESHOLD = 25
DILATE_ITERATIONS = 2

# The camera burns a date/time string into the top-left corner. Motion diffs
# against a running average, so only the digit that just ticked differs and the
# blob is far too small to clear any sane threshold. Occupancy diffs against a
# baseline captured hours or days earlier, where every digit differs at once.
# Measured on a real frame from this camera, that produces a 0.418% blob, the
# same order as the 0.5% a real cat has to clear. Blanking the band in both
# images removes the whole failure mode instead of hiding it under a threshold.
OVERLAY_ROWS = 40


@dataclass(frozen=True)
class Change:
    """How big the largest changed region is, and how solidly it is filled.

    `solidity` is the contour's area over its convex hull's area, so 1.0 is a
    filled blob and a low value is a sparse or ragged one. It exists because a
    frame that is merely misregistered against its reference, which is what the
    camera creep in the README produces, lights up every edge in the scene at
    once; dilation then merges those ghost lines into one contour that can be
    larger in area than a cat but is mostly holes. Measured 2026-08-21 on the
    real baselines, a pure 5 to 120px shift scores 0.26 to 0.79, while real
    objects added to an otherwise identical scene score 0.82 to 0.99.

    Hull, not bounding box. Bounding-box fill was measured on the same frames
    and does not separate the two cases: misregistration scored 0.11 to 0.77
    there, and while a compact added object scored 0.79 to 0.98, a non-convex
    one dropped to 0.46, straight into the middle of the drift range. That
    ratio punishes any elongated shape, and a cat with her tail out is
    elongated. A hull is not fooled by elongation, only by raggedness, which is
    the thing actually being asked about.
    """

    area_fraction: float
    solidity: float
    bbox: tuple[int, int, int, int]


def prepare(frame: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), BLUR_KERNEL, 0)


def mask_overlay(gray: np.ndarray) -> np.ndarray:
    masked = gray.copy()
    masked[:OVERLAY_ROWS] = 0
    return masked


def largest_change(gray: np.ndarray, reference: np.ndarray) -> Change | None:
    delta = cv2.absdiff(gray, reference)
    thresholded = cv2.threshold(delta, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)[1]
    thresholded = cv2.dilate(thresholded, None, iterations=DILATE_ITERATIONS)
    contours, _ = cv2.findContours(
        thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    height, width = gray.shape
    x, y, w, h = cv2.boundingRect(largest)
    area = cv2.contourArea(largest)
    hull_area = cv2.contourArea(cv2.convexHull(largest))
    return Change(
        area_fraction=area / (height * width),
        # A contour of two collinear points has no hull to fill. It has no area
        # either, so it is not a cat, and 0.0 says that without a special case
        # downstream.
        solidity=area / hull_area if hull_area > 0 else 0.0,
        bbox=(int(x), int(y), int(w), int(h)),
    )
