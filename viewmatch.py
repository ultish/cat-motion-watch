"""Track whether the view still matches the last one we confirmed.

This is not presence detection and it must not be described as one. Anyone can
repoint this camera at any time, so there is no fixed frame to call "the
enclosure" and no photo of it empty to compare against. What is left is a
weaker, honest question: does the picture still look like the picture we last
anchored on? A "differs" answer can mean she left, or moved somewhere else in
the same view, or that a blanket got folded. It cannot tell you which.

The camera moving is told from the cat moving by size and by persistence, not
by recognising anything. Measured on this camera 2026-08-21:

    cat-sized movement, camera untouched     up to 8% of frame, and transient
    a single one-tap reposition              38.6% to 67.2%, and permanent

Permanent is the load-bearing half. A cat crossing the frame is a second or two
of change; a camera that has been repointed differs from its old reference for
as long as it stays there, which is why the reposition test is a sustained one
and a single spike is ignored.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from framediff import changed_fraction, largest_change, mask_overlay, prepare

log = logging.getLogger("viewmatch")


class ViewState(Enum):
    MATCHES = auto()
    DIFFERS = auto()
    REPOSITIONING = auto()


def _format_duration(seconds: float) -> str:
    minutes, remaining = divmod(int(seconds), 60)
    return f"{minutes}m {remaining:02d}s"


# eq=False keeps identity comparison: the default __eq__ would compare the numpy
# frames elementwise and raise on the ambiguous truth value.
@dataclass(frozen=True, eq=False)
class ViewEvent:
    timestamp: datetime
    frame: np.ndarray
    kind: Literal["view_rebaselined", "view_differs", "view_matches"]
    area_fraction: float
    held_seconds: float

    @property
    def title(self) -> str:
        return {
            "view_rebaselined": "Camera view reset",
            "view_differs": "View no longer matches",
            "view_matches": "View matches again",
        }[self.kind]

    def describe(self) -> str:
        if self.kind == "view_rebaselined":
            return (
                "camera view reset, new baseline captured after "
                f"{_format_duration(self.held_seconds)} settling"
            )
        if self.kind == "view_differs":
            return (
                f"differs from last known view: {self.area_fraction:.2%} of frame, "
                f"held {_format_duration(self.held_seconds)}"
            )
        return f"matches last known view again after {_format_duration(self.held_seconds)}"


def load_baseline(path: Path) -> np.ndarray | None:
    return cv2.imread(str(path)) if path.is_file() else None


def save_baseline(path: Path, frame: np.ndarray) -> None:
    """Write the baseline so a crash mid-write cannot poison the next start.

    A half-written JPEG reads back as None, which would silently look identical
    to having no baseline at all and would rebaseline onto whatever was in frame
    at restart. Writing beside the target and renaming makes the swap atomic, so
    the file on disk is always one complete frame or the previous one.
    """
    # Encoded here rather than through cv2.imwrite() because imwrite picks its
    # codec from the filename, and the temp file's name deliberately is not the
    # real one. The bytes are always JPEG whatever BASELINE_PATH is called.
    encoded, buffer = cv2.imencode(".jpg", frame)
    if not encoded:
        raise OSError(f"cv2.imencode failed for the baseline bound for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_bytes(buffer.tobytes())
    os.replace(temporary, path)


class ViewWatcher:
    def __init__(
        self,
        baseline_path: Path,
        reposition_fraction: float,
        reposition_hold_seconds: float,
        settle_seconds: float,
        differs_area_fraction: float,
        differs_hold_seconds: float,
        # Monotonic, not wall clock, so a laptop waking from sleep or an NTP step
        # cannot collapse the settle timer or the differs debounce.
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._baseline_path = baseline_path
        self._reposition_fraction = reposition_fraction
        self._reposition_hold_seconds = reposition_hold_seconds
        self._settle_seconds = settle_seconds
        self._differs_area_fraction = differs_area_fraction
        self._differs_hold_seconds = differs_hold_seconds
        self._clock = clock

        self._state = ViewState.MATCHES
        self._baseline: np.ndarray | None = None
        self._reposition_since: float | None = None
        self._settle_anchor: np.ndarray | None = None
        self._settle_deadline: float | None = None
        self._pending_since: float | None = None

        stored = load_baseline(baseline_path)
        if stored is not None:
            self._baseline = mask_overlay(prepare(stored))
            log.info("loaded baseline %s %s", baseline_path, self._baseline.shape)

    @property
    def state(self) -> ViewState:
        return self._state

    @property
    def repositioning(self) -> bool:
        return self._state is ViewState.REPOSITIONING

    @property
    def has_baseline(self) -> bool:
        return self._baseline is not None

    def process(self, frame: np.ndarray) -> ViewEvent | None:
        gray = mask_overlay(prepare(frame))
        now = self._clock()

        # No baseline at all, or one shot at a resolution this stream no longer
        # sends. Either way there is nothing to compare against, so the honest
        # move is to anchor on what is in front of us and say so.
        if self._baseline is None or self._baseline.shape != gray.shape:
            return self._adopt(frame, gray, now, held=0.0)

        if self._state is ViewState.REPOSITIONING:
            return self._settling(frame, gray, now)

        if changed_fraction(gray, self._baseline) >= self._reposition_fraction:
            if self._reposition_since is None:
                self._reposition_since = now
            elif now - self._reposition_since >= self._reposition_hold_seconds:
                log.info("view changed by more than a cat can move, waiting for it "
                         "to settle for %.0fs", self._settle_seconds)
                self._state = ViewState.REPOSITIONING
                self._settle_anchor = gray
                self._settle_deadline = now + self._settle_seconds
                self._pending_since = None
            return None
        self._reposition_since = None

        return self._matching(frame, gray, now)

    def _settling(self, frame: np.ndarray, gray: np.ndarray, now: float) -> ViewEvent | None:
        """Wait for the picture to stop moving, not for it to match anything.

        The obvious test is "has it stopped differing from the baseline", and it
        never once comes back true: a camera parked somewhere new differs from
        its old baseline permanently, so that timer resets forever and nothing is
        ever adopted. What settling actually asks is whether the view has stopped
        changing, which is a question about recent frames. Every frame that has
        moved a reposition-sized distance from the anchor re-anchors and restarts
        the clock, so someone still nudging the camera keeps holding it open.
        """
        assert self._settle_anchor is not None and self._settle_deadline is not None
        if changed_fraction(gray, self._settle_anchor) >= self._reposition_fraction:
            self._settle_anchor = gray
            self._settle_deadline = now + self._settle_seconds
            return None
        if now < self._settle_deadline:
            return None
        return self._adopt(frame, gray, now, held=self._settle_seconds)

    def _matching(self, frame: np.ndarray, gray: np.ndarray, now: float) -> ViewEvent | None:
        change = largest_change(gray, self._baseline)
        area_fraction = 0.0 if change is None else change.area_fraction
        differs = area_fraction >= self._differs_area_fraction

        if differs is (self._state is ViewState.DIFFERS):
            self._pending_since = None
            return None

        if self._pending_since is None:
            self._pending_since = now
            return None
        held = now - self._pending_since
        if held < self._differs_hold_seconds:
            return None

        self._pending_since = None
        self._state = ViewState.DIFFERS if differs else ViewState.MATCHES
        return ViewEvent(
            timestamp=datetime.now(),
            frame=frame,
            kind="view_differs" if differs else "view_matches",
            area_fraction=area_fraction,
            held_seconds=held,
        )

    def _adopt(
        self, frame: np.ndarray, gray: np.ndarray, now: float, held: float
    ) -> ViewEvent:
        save_baseline(self._baseline_path, frame)
        self._baseline = gray
        self._state = ViewState.MATCHES
        self._reposition_since = None
        self._settle_anchor = None
        self._settle_deadline = None
        self._pending_since = None
        log.info("new baseline written to %s", self._baseline_path)
        return ViewEvent(
            timestamp=datetime.now(),
            frame=frame,
            kind="view_rebaselined",
            area_fraction=0.0,
            held_seconds=held,
        )
