from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from typing import Literal

import numpy as np
from ultralytics import YOLO

# COCO class 15 is `cat`. Passing it to predict() means the model never reports
# the person, dog or couch boxes this app would only throw away.
CAT_CLASS_ID = 15


class PresenceState(Enum):
    PRESENT = auto()
    ABSENT = auto()


def _format_duration(seconds: float) -> str:
    minutes, remaining = divmod(int(seconds), 60)
    return f"{minutes}m {remaining:02d}s"


# eq=False keeps identity comparison: the default __eq__ would compare the numpy
# frames elementwise and raise on the ambiguous truth value.
@dataclass(frozen=True, eq=False)
class PresenceEvent:
    timestamp: datetime
    frame: np.ndarray
    kind: Literal["cat_missing", "cat_returned"]
    absent_seconds: float

    @property
    def title(self) -> str:
        return "Cat missing" if self.kind == "cat_missing" else "Cat back in frame"

    def describe(self) -> str:
        duration = _format_duration(self.absent_seconds)
        if self.kind == "cat_missing":
            return f"no cat detected for {duration}"
        return f"cat detected again after {duration} out of frame"


class PresenceDetector:
    def __init__(
        self,
        absent_timeout_seconds: float,
        check_interval_seconds: float,
        confidence_threshold: float,
        model_path: str = "yolov8n.pt",
    ) -> None:
        self._absent_timeout_seconds = absent_timeout_seconds
        self._check_interval_seconds = check_interval_seconds
        self._confidence_threshold = confidence_threshold
        # Loading the weights costs about a second, so it happens here and never
        # on the frame path.
        self._model = YOLO(model_path)
        self._state = PresenceState.PRESENT
        # Every clock here is monotonic, not wall clock, so a laptop waking from
        # sleep or an NTP step cannot stretch or collapse the absence timeout.
        self._last_seen_clock = time.monotonic()
        self._next_check_clock = time.monotonic()

    def process(self, frame: np.ndarray) -> PresenceEvent | None:
        clock = time.monotonic()
        # Called on every decoded frame, roughly 15 a second. Inference is orders
        # of magnitude slower than that, so most frames return here untouched.
        if clock < self._next_check_clock:
            return None
        self._next_check_clock = clock + self._check_interval_seconds

        result = self._model.predict(
            frame,
            classes=[CAT_CLASS_ID],
            conf=self._confidence_threshold,
            verbose=False,
        )[0]

        if len(result.boxes) > 0:
            absent_seconds = clock - self._last_seen_clock
            self._last_seen_clock = clock
            if self._state is PresenceState.ABSENT:
                self._state = PresenceState.PRESENT
                return PresenceEvent(
                    timestamp=datetime.now(),
                    frame=frame,
                    kind="cat_returned",
                    absent_seconds=absent_seconds,
                )
            return None

        absent_seconds = clock - self._last_seen_clock
        if (
            self._state is PresenceState.PRESENT
            and absent_seconds >= self._absent_timeout_seconds
        ):
            self._state = PresenceState.ABSENT
            return PresenceEvent(
                timestamp=datetime.now(),
                frame=frame,
                kind="cat_missing",
                absent_seconds=absent_seconds,
            )
        return None
