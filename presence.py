from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from typing import Literal

import numpy as np

from occupancy import SweepResult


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
            return f"no change from the empty baseline at any position for {duration}"
        return f"cat found again after {duration} of empty sweeps"


class PresenceDetector:
    """Present or absent, decided by sweeps rather than by single frames.

    Sweeps are minutes apart, so the timeout is cumulative time since the last
    sweep that found her somewhere, not a count of consecutive misses. One empty
    sweep never fires an alert on its own; enough of them to span the timeout do.
    """

    def __init__(self, absent_timeout_seconds: float) -> None:
        self._absent_timeout_seconds = absent_timeout_seconds
        self._state = PresenceState.PRESENT
        # Monotonic, not wall clock, so a laptop waking from sleep or an NTP step
        # cannot stretch or collapse the absence timeout. Starting the clock here
        # assumes she is in there at startup, which stops a restart from firing a
        # missing alert before any sweep has produced evidence either way.
        self._last_seen_clock = time.monotonic()

    @property
    def state(self) -> PresenceState:
        return self._state

    def record_sweep(self, result: SweepResult) -> PresenceEvent | None:
        # A sweep cut short by a dropped stream found nothing because it stopped
        # looking, not because the enclosure is empty. Counting that toward the
        # timeout would let a flaky connection raise a missing alert on its own.
        # A short sweep that did find her is still good news, so it still counts.
        if not result.checks:
            return None
        if not result.seen and not result.complete:
            return None

        clock = time.monotonic()
        absent_seconds = clock - self._last_seen_clock

        if result.seen:
            self._last_seen_clock = clock
            if self._state is PresenceState.ABSENT:
                self._state = PresenceState.PRESENT
                return PresenceEvent(
                    timestamp=datetime.now(),
                    frame=result.best_frame,
                    kind="cat_returned",
                    absent_seconds=absent_seconds,
                )
            return None

        if (
            self._state is PresenceState.PRESENT
            and absent_seconds >= self._absent_timeout_seconds
        ):
            self._state = PresenceState.ABSENT
            return PresenceEvent(
                timestamp=datetime.now(),
                frame=result.best_frame,
                kind="cat_missing",
                absent_seconds=absent_seconds,
            )
        return None
