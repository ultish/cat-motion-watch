"""Capture the empty-enclosure reference photos that presence detection needs.

Run this ONLY at a moment you have confirmed the enclosure is empty, such as
during a cleaning break. Every frame it saves becomes the definition of "nothing
here". Capturing with the cat inside teaches the detector that her presence is
the normal state, and it will then never report her missing, which is precisely
backwards and gives no warning that anything is wrong.

    python capture_baselines.py            # sweep and write baselines/*.jpg
    python capture_baselines.py --check    # sweep and score against existing
                                           # baselines, writing nothing
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

import cv2

from config import Config
from occupancy import (
    OccupancySweeper,
    baseline_path,
    load_baselines,
    sweep_frames,
)
from ptz import SWEEP_ORDER, PtzClient
from whep import WhepStream

log = logging.getLogger("capture_baselines")


async def run(config: Config, output_dir: Path, check_only: bool) -> int:
    ptz = PtzClient.from_config(config)

    sweeper = None
    if check_only:
        baselines = load_baselines(output_dir)
        if not baselines.complete:
            log.error("no baseline for %s in %s", ", ".join(baselines.missing), output_dir)
            return 1
        sweeper = OccupancySweeper(
            ptz=ptz,
            baselines=baselines,
            min_area_fraction=config.presence_occupancy_area_fraction,
            min_solidity=config.presence_occupancy_min_solidity,
        )

    async with WhepStream(config.whep_url) as stream:
        frame_iter = stream.frames()
        captured = await sweep_frames(ptz, lambda: anext(frame_iter))

    if len(captured) != len(SWEEP_ORDER):
        log.error("sweep captured %d of %d positions, not writing a partial set",
                  len(captured), len(SWEEP_ORDER))
        return 1

    if check_only:
        assert sweeper is not None
        for position, frame in captured:
            check = sweeper.check_frame(position, frame)
            log.info("%-7s differs from baseline by %.4f at solidity %.3f -> %s",
                     position, check.area_fraction, check.solidity,
                     "OCCUPIED" if check.occupied else "empty")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    for position, frame in captured:
        path = baseline_path(output_dir, position)
        if not cv2.imwrite(str(path), frame):
            raise OSError(f"cv2.imwrite failed for {path}")
        log.info("wrote %s", path)
    print(f"wrote {len(captured)} baselines to {output_dir}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="where to write, default BASELINE_DIR from .env",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="sweep and score against the existing baselines, writing nothing",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s"
    )
    for noisy in ("aiortc", "aioice", "av", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    config = Config.from_env()
    output_dir = args.output_dir or config.baseline_dir
    if not args.check:
        log.warning("capturing baselines: everything visible now becomes 'empty'")
    raise SystemExit(asyncio.run(run(config, output_dir, args.check)))


if __name__ == "__main__":
    main()
