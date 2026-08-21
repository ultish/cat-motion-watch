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
    area_fraction: float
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
    return Change(
        area_fraction=cv2.contourArea(largest) / (height * width),
        bbox=(int(x), int(y), int(w), int(h)),
    )
