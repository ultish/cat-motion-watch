"""Refresh debug/sdXX.jpg from every MediaMTX path sd01–sd32.

Usage: python capture_debug.py

Overwrites existing stills. Paths that connect but never decode a frame are
left as-is (or absent) and listed in debug/manifest.txt as no publisher.
debug/ is gitignored — do not commit guest-room stills.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from pathlib import Path

import cv2

from whep import WhepStream

log = logging.getLogger("capture_debug")

ORIGIN = "https://spr.pawshotel.au"
CAMS = [f"sd{n:02d}" for n in range(1, 33)]
OUT_DIR = Path(__file__).resolve().parent / "debug"


async def grab_one(cam: str, dest: Path, timeout: float) -> str:
    url = f"{ORIGIN}/{cam}/whep"
    started = time.monotonic()

    async def _run() -> str:
        async with WhepStream(url) as stream:
            async for frame in stream.frames():
                if frame.size == 0:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(dest), frame):
                    return f"{cam}: imwrite failed"
                elapsed = time.monotonic() - started
                h, w = frame.shape[:2]
                return f"{cam}: ok {w}x{h} {dest.stat().st_size}B in {elapsed:.1f}s"
            return f"{cam}: track ended with no frame"

    try:
        return await asyncio.wait_for(_run(), timeout=timeout)
    except asyncio.TimeoutError:
        return f"{cam}: no frame in {timeout:.0f}s (path up, likely no publisher)"
    except Exception as exc:
        return f"{cam}: {type(exc).__name__}: {exc}"


async def capture(
    cams: list[str],
    out_dir: Path,
    timeout: float,
    retry_timeout: float,
    concurrency: int,
) -> list[str]:
    sem = asyncio.Semaphore(concurrency)

    async def limited(cam: str, limit: float) -> str:
        async with sem:
            dest = out_dir / f"{cam}.jpg"
            result = await grab_one(cam, dest, limit)
            log.info("%s", result)
            return result

    results = list(await asyncio.gather(*(limited(cam, timeout) for cam in cams)))
    by_cam = {line.split(":", 1)[0]: line for line in results}
    misses = [cam for cam in cams if not by_cam[cam].startswith(f"{cam}: ok ")]
    if misses and retry_timeout > timeout:
        log.info("retrying %d cams at %.0fs: %s", len(misses), retry_timeout, ", ".join(misses))
        retries = await asyncio.gather(*(limited(cam, retry_timeout) for cam in misses))
        for line in retries:
            by_cam[line.split(":", 1)[0]] = line
    return [by_cam[cam] for cam in cams]


def write_manifest(out_dir: Path, results: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.txt").write_text("\n".join(results) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh debug stills from sd01–sd32.")
    parser.add_argument(
        "--cams",
        default=",".join(CAMS),
        help="comma-separated path names (default: sd01–sd32)",
    )
    parser.add_argument("--timeout", type=float, default=25.0, help="seconds per cam")
    parser.add_argument(
        "--retry-timeout",
        type=float,
        default=40.0,
        help="second pass for cams that missed a frame (0 to skip)",
    )
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    for noisy in ("aiortc", "aioice", "av", "urllib3", "charset_normalizer", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    cams = [c.strip() for c in args.cams.split(",") if c.strip()]
    results = asyncio.run(
        capture(cams, args.out, args.timeout, args.retry_timeout, args.concurrency)
    )
    write_manifest(args.out, results)
    ok = sum(1 for line in results if ": ok " in line)
    for line in results:
        print(line)
    print(f"done: {ok}/{len(results)} snapshots in {args.out}")


if __name__ == "__main__":
    main()
