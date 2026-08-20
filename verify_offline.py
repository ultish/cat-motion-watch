"""Offline checks for cat-motion-watch.

Runs the whole app except the live stream. Touches no network and publishes to
no real ntfy topic. Run it with `python verify_offline.py`.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import numpy as np

import config
from config import Config
from motion import MotionDetector

FRAME_HEIGHT, FRAME_WIDTH = 720, 1280
RECT = (400, 300, 200, 150)
MOVED_RECT = (700, 300, 200, 150)


def synthetic_frame(rect: tuple[int, int, int, int] | None = None) -> np.ndarray:
    frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 40, dtype=np.uint8)
    if rect is not None:
        x, y, w, h = rect
        frame[y : y + h, x : x + w] = 255
    return frame


def seeded_detector(cooldown_seconds: float) -> MotionDetector:
    detector = MotionDetector(min_area_fraction=0.005, cooldown_seconds=cooldown_seconds)
    for _ in range(10):
        assert detector.process(synthetic_frame()) is None, "static frame fired an event"
    return detector


def check_config_defaults() -> None:
    with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
        config, "load_dotenv", lambda *a, **k: None
    ):
        cfg = Config.from_env()

    assert cfg.whep_url == "https://spr.pawshotel.au/sd24/whep", cfg.whep_url
    assert cfg.ntfy_topic is None, cfg.ntfy_topic
    assert cfg.snapshot_dir == Path("./snapshots"), cfg.snapshot_dir
    assert cfg.motion_cooldown_seconds == 20.0, cfg.motion_cooldown_seconds
    assert cfg.motion_area_fraction == 0.005, cfg.motion_area_fraction
    print(f"  defaults: {cfg}")


def check_config_parses_strings_to_types() -> None:
    env = {
        "WHEP_URL": "https://example.invalid/whep",
        "NTFY_TOPIC": "fake-topic-offline-only",
        "SNAPSHOT_DIR": "/tmp/shots",
        "MOTION_COOLDOWN_SECONDS": "2.5",
        "MOTION_AREA_FRACTION": "0.01",
    }
    with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
        config, "load_dotenv", lambda *a, **k: None
    ):
        cfg = Config.from_env()

    assert cfg.ntfy_topic == "fake-topic-offline-only", cfg.ntfy_topic
    assert cfg.snapshot_dir == Path("/tmp/shots"), cfg.snapshot_dir
    assert isinstance(cfg.motion_cooldown_seconds, float), type(cfg.motion_cooldown_seconds)
    assert cfg.motion_cooldown_seconds == 2.5, cfg.motion_cooldown_seconds
    assert cfg.motion_area_fraction == 0.01, cfg.motion_area_fraction
    print(f"  parsed: cooldown={cfg.motion_cooldown_seconds!r} area={cfg.motion_area_fraction!r}")


def check_detector_fires_on_moving_rectangle() -> None:
    detector = seeded_detector(cooldown_seconds=20.0)
    event = detector.process(synthetic_frame(RECT))
    assert event is not None, "a 200x150 bright rectangle produced no event"

    rx, ry, rw, rh = RECT
    x, y, w, h = event.bbox
    assert x <= rx and y <= ry, f"bbox origin {event.bbox} misses rect origin {RECT}"
    assert x + w >= rx + rw and y + h >= ry + rh, f"bbox {event.bbox} does not cover {RECT}"
    assert w < rw * 1.5 and h < rh * 1.5, f"bbox {event.bbox} wildly larger than {RECT}"

    drawn_fraction = (rw * rh) / (FRAME_HEIGHT * FRAME_WIDTH)
    assert 0.005 < event.area_fraction < drawn_fraction * 2, event.area_fraction
    assert event.label is None, event.label
    print(f"  bbox={event.bbox} rect={RECT}")
    print(f"  area_fraction={event.area_fraction:.5f} (rectangle covers {drawn_fraction:.5f})")


def check_cooldown_suppresses_second_event() -> None:
    detector = seeded_detector(cooldown_seconds=20.0)
    first = detector.process(synthetic_frame(RECT))
    assert first is not None
    suppressed = detector.process(synthetic_frame(MOVED_RECT))
    assert suppressed is None, f"cooldown did not suppress, got {suppressed}"

    control = seeded_detector(cooldown_seconds=0.0)
    assert control.process(synthetic_frame(RECT)) is not None
    fired = control.process(synthetic_frame(MOVED_RECT))
    assert fired is not None, "zero-cooldown control did not fire on the moved rectangle"

    print(f"  cooldown=20s: second frame suppressed (returned {suppressed})")
    print(f"  cooldown=0s:  same second frame fired, bbox={fired.bbox}")


CHECKS = [
    check_config_defaults,
    check_config_parses_strings_to_types,
    check_detector_fires_on_moving_rectangle,
    check_cooldown_suppresses_second_event,
]


def main() -> None:
    for check in CHECKS:
        print(f"{check.__name__} ...")
        check()
        print("  OK\n")
    print(f"all {len(CHECKS)} checks passed")


if __name__ == "__main__":
    main()
