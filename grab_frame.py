from __future__ import annotations

import argparse
import asyncio
import logging

import cv2

from config import Config
from whep import WhepStream

log = logging.getLogger("grab_frame")

# The first several frames after connecting can be undecodable P-frames
# waiting on a keyframe (see README), so skip past that burst before saving.
SKIP_FRAMES = 15


async def grab(whep_url: str, out_path: str) -> None:
    async with WhepStream(whep_url) as stream:
        count = 0
        async for frame in stream.frames():
            count += 1
            if count > SKIP_FRAMES:
                if not cv2.imwrite(out_path, frame):
                    raise OSError(f"cv2.imwrite failed for {out_path}")
                log.info("saved %s (frame %d)", out_path, count)
                return


def main() -> None:
    parser = argparse.ArgumentParser(description="Save one frame from the WHEP stream.")
    parser.add_argument("out_path")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    asyncio.run(grab(Config.from_env().whep_url, args.out_path))


if __name__ == "__main__":
    main()
