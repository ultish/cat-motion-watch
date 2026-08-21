from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import cv2
import numpy as np

from framediff import largest_change, prepare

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

    def reset(self) -> None:
        """Forget the reference frame, so the next frame reseeds it.

        Called when the view watcher adopts a new baseline. Anyone can repoint
        this camera, and the reference built before that describes a view it is
        no longer aimed at, so without this the first frames at the new position
        diff against the wrong scene and report the camera's travel as motion.
        """
        self._reference = None

    def process(self, frame: np.ndarray) -> MotionEvent | None:
        gray = prepare(frame)

        if self._reference is None:
            self._reference = gray.astype(np.float32)
            return None

        change = largest_change(gray, cv2.convertScaleAbs(self._reference))
        cv2.accumulateWeighted(gray, self._reference, self._alpha)

        if change is None or change.area_fraction < self._min_area_fraction:
            return None

        # The cooldown runs off the monotonic clock, not the wall clock, so a
        # laptop waking from sleep or an NTP step cannot stretch or collapse it.
        clock = time.monotonic()
        if self._last_event_clock is not None:
            if clock - self._last_event_clock < self._cooldown_seconds:
                return None

        self._last_event_clock = clock
        x, y, w, h = change.bbox
        # Marking up a copy, not the caller's frame: the same frame is still in
        # flight elsewhere in the watch loop and must see clean pixels.
        annotated = frame.copy()
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)
        return MotionEvent(
            timestamp=datetime.now(),
            frame=annotated,
            area_fraction=change.area_fraction,
            bbox=change.bbox,
        )
