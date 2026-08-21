from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from framediff import largest_change, mask_overlay, prepare
from ptz import SWEEP_ORDER, PtzClient

log = logging.getLogger("occupancy")

# A tap takes a moment to travel and the H264 picture needs a few frames to
# settle after the view slews. Three seconds per position matched the manual
# calibration; six positions plus the trip home puts one sweep at roughly 25
# seconds of real time, which is why sweeps are minutes apart and not seconds.
SETTLE_SECONDS = 3.0

# Pulling one frame per position is not enough. Nothing drains the aiortc track
# queue while the camera is moving, so the next frame to arrive can be one that
# was decoded seconds ago, mid-slew. Draining continuously for the whole settle
# window and keeping the last frame serves both purposes at once: it empties the
# backlog and it guarantees the kept frame was decoded after the head stopped.
NextFrame = Callable[[], Awaitable[np.ndarray]]


class OccupancyError(RuntimeError):
    pass


@dataclass(frozen=True, eq=False)
class BaselineSet:
    """Prepared grayscale photos of the enclosure with nothing in it."""

    grays: dict[str, np.ndarray]

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(p for p in SWEEP_ORDER if p not in self.grays)

    @property
    def complete(self) -> bool:
        return not self.missing


@dataclass(frozen=True, eq=False)
class PositionCheck:
    position: str
    frame: np.ndarray
    area_fraction: float
    solidity: float
    occupied: bool


@dataclass(frozen=True, eq=False)
class SweepResult:
    checks: tuple[PositionCheck, ...]
    complete: bool

    @property
    def seen(self) -> bool:
        return any(check.occupied for check in self.checks)

    @property
    def occupied_positions(self) -> tuple[str, ...]:
        return tuple(check.position for check in self.checks if check.occupied)

    @property
    def all_occupied(self) -> bool:
        """Every position differs from its baseline, which one cat cannot cause.

        She can only be in one place. Six hits at once means the frames no longer
        line up with the baselines at all, and the usual reason is that the head
        has crept off the framing the baselines were shot at (see README, the
        camera walks about 35px right per sweep). Left unsaid this fails silently
        in the worst direction: every sweep reads as 'she is here' and the missing
        alert never fires again.
        """
        return bool(self.checks) and all(check.occupied for check in self.checks)

    @property
    def best_frame(self) -> np.ndarray:
        """The frame that differed most from its baseline.

        For a sweep that found her this is the view she is in. For one that did
        not, it is the closest thing to a hit, which is the most useful thing to
        put in front of an owner being told to go and check.
        """
        return max(self.checks, key=lambda check: check.area_fraction).frame

    def describe(self) -> str:
        """Both numbers per position, because both decide the verdict.

        Area alone was ambiguous in the logs the moment the camera started
        creeping: six positions all reading a few percent looked identical to
        six positions all holding a cat. The solidity beside it is what says
        which, and it is also the number to recalibrate against.
        """
        return " ".join(
            f"{check.position}={check.area_fraction:.2%}/sol{check.solidity:.2f}"
            for check in self.checks
        )


def baseline_path(directory: Path, position: str) -> Path:
    return directory / f"{position}.jpg"


def load_baselines(directory: Path) -> BaselineSet:
    grays: dict[str, np.ndarray] = {}
    for position in SWEEP_ORDER:
        path = baseline_path(directory, position)
        image = cv2.imread(str(path)) if path.is_file() else None
        if image is None:
            continue
        grays[position] = mask_overlay(prepare(image))
    return BaselineSet(grays=grays)


async def _settled_frame(next_frame: NextFrame, seconds: float) -> np.ndarray:
    deadline = time.monotonic() + seconds
    frame = await next_frame()
    drained = 1
    while time.monotonic() < deadline:
        frame = await next_frame()
        drained += 1
    log.debug("drained %d frames over %.1fs settle", drained, seconds)
    return frame


async def sweep_frames(
    ptz: PtzClient,
    next_frame: NextFrame,
    settle_seconds: float = SETTLE_SECONDS,
) -> list[tuple[str, np.ndarray]]:
    """Visit every calibrated position, capture one settled frame at each.

    Returns fewer than the full set when the stream ends part-way through. The
    camera is walked back to home either way, because it has no absolute homing:
    a sweep that gave up off-centre would strand every sweep after it.
    """
    captured: list[tuple[str, np.ndarray]] = []
    try:
        for position in SWEEP_ORDER:
            await asyncio.to_thread(ptz.goto, position)
            captured.append((position, await _settled_frame(next_frame, settle_seconds)))
    except StopAsyncIteration:
        log.warning("stream ended mid-sweep, %d of %d positions captured",
                    len(captured), len(SWEEP_ORDER))
    finally:
        await asyncio.to_thread(ptz.goto, "home")
    return captured


class OccupancySweeper:
    def __init__(
        self,
        ptz: PtzClient,
        baselines: BaselineSet,
        min_area_fraction: float,
        min_solidity: float,
        settle_seconds: float = SETTLE_SECONDS,
    ) -> None:
        if not baselines.complete:
            raise OccupancyError(f"no baseline for {', '.join(baselines.missing)}")
        self._ptz = ptz
        self._baselines = baselines
        self._min_area_fraction = min_area_fraction
        self._min_solidity = min_solidity
        self._settle_seconds = settle_seconds

    def check_frame(self, position: str, frame: np.ndarray) -> PositionCheck:
        gray = mask_overlay(prepare(frame))
        baseline = self._baselines.grays[position]
        if gray.shape != baseline.shape:
            raise OccupancyError(
                f"baseline for {position} is {baseline.shape} but the stream is "
                f"{gray.shape}; recapture with `python capture_baselines.py`"
            )
        change = largest_change(gray, baseline)
        area_fraction = 0.0 if change is None else change.area_fraction
        solidity = 0.0 if change is None else change.solidity
        return PositionCheck(
            position=position,
            frame=frame,
            area_fraction=area_fraction,
            solidity=solidity,
            # Both, because area alone cannot survive this camera's creep. The
            # head does not come back to the same framing even when a sweep's
            # taps net to zero, and a shifted frame differs from its baseline
            # over a far wider area than a cat does: measured on the real
            # baselines, 2 to 47% against her 0.5 to 4%. What separates them is
            # shape. She is one filled blob; misregistration is a sprawl of edge
            # ghosts that fills little of the hull around it.
            occupied=(
                area_fraction >= self._min_area_fraction
                and solidity >= self._min_solidity
            ),
        )

    async def sweep(self, next_frame: NextFrame) -> SweepResult:
        captured = await sweep_frames(self._ptz, next_frame, self._settle_seconds)
        checks = tuple(
            self.check_frame(position, frame) for position, frame in captured
        )
        return SweepResult(checks=checks, complete=len(captured) == len(SWEEP_ORDER))
