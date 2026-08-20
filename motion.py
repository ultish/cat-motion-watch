from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import cv2
import numpy as np

# `label` is the seam for a later object-detection pass. A classifier with the
# signature `classify(frame, bbox) -> str | None` would run between detection
# and notification and fill it in. Nothing implements that today.


# eq=False keeps identity comparison: the default __eq__ would compare the numpy
# frames elementwise and raise on the ambiguous truth value.
@dataclass(frozen=True, eq=False)
class MotionEvent:
    timestamp: datetime
    frame: np.ndarray
    area_fraction: float
    bbox: tuple[int, int, int, int]
    kind: Literal["motion"] = "motion"
    label: str | None = None
    title: str = "Cat motion"

    def describe(self) -> str:
        return f"{self.area_fraction:.2%} of frame moved"


class MotionDetector:
    # alpha 0.02 is about 3.5s of averaging at 14fps: fast enough to absorb
    # gradual lighting drift, slow enough that a barely-moving cat is not
    # blended into the reference the way alpha 0.05 does.
    def __init__(
        self,
        min_area_fraction: float,
        cooldown_seconds: float,
        alpha: float = 0.02,
    ) -> None:
        self._min_area_fraction = min_area_fraction
        self._cooldown_seconds = cooldown_seconds
        self._alpha = alpha
        self._reference: np.ndarray | None = None
        self._last_event_clock: float | None = None

    def process(self, frame: np.ndarray) -> MotionEvent | None:
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)

        if self._reference is None:
            self._reference = gray.astype(np.float32)
            return None

        delta = cv2.absdiff(gray, cv2.convertScaleAbs(self._reference))
        cv2.accumulateWeighted(gray, self._reference, self._alpha)

        thresholded = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresholded = cv2.dilate(thresholded, None, iterations=2)
        contours, _ = cv2.findContours(
            thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        height, width = gray.shape
        area_fraction = cv2.contourArea(largest) / (height * width)
        if area_fraction < self._min_area_fraction:
            return None

        # The cooldown runs off the monotonic clock, not the wall clock, so a
        # laptop waking from sleep or an NTP step cannot stretch or collapse it.
        clock = time.monotonic()
        if self._last_event_clock is not None:
            if clock - self._last_event_clock < self._cooldown_seconds:
                return None

        self._last_event_clock = clock
        x, y, w, h = cv2.boundingRect(largest)
        # Marking up a copy, not the caller's frame: the presence detector runs
        # on the same frame later in the watch loop and must see clean pixels,
        # not a green rectangle YOLO would have to interpret.
        annotated = frame.copy()
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)
        return MotionEvent(
            timestamp=datetime.now(),
            frame=annotated,
            area_fraction=area_fraction,
            bbox=(int(x), int(y), int(w), int(h)),
        )
