"""Offline checks for cat-motion-watch.

Runs the whole app except the live stream. Touches no network and publishes to
no real ntfy topic. Run it with `python verify_offline.py`.
"""

from __future__ import annotations

import asyncio
import os
import signal
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from unittest import mock
from urllib.parse import urljoin

import cv2
import numpy as np

import config
import notify
import whep
from config import Config
from motion import MotionDetector, MotionEvent
from notify import NtfyNotifier, SnapshotNotifier
from watch import build_notifiers, dispatch
from whep import WhepStream

JPEG_MAGIC = b"\xff\xd8\xff"
FAKE_TOPIC = "fake-topic-offline-only-do-not-publish"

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


def synthetic_event() -> MotionEvent:
    return MotionEvent(
        timestamp=datetime(2026, 8, 20, 14, 30, 5),
        frame=synthetic_frame(RECT),
        area_fraction=0.0368,
        bbox=RECT,
    )


def check_ntfy_builds_the_right_request() -> None:
    event = synthetic_event()
    with mock.patch.object(notify.requests, "put") as put:
        NtfyNotifier(FAKE_TOPIC).notify(event)

    assert put.call_count == 1, put.call_count
    url = put.call_args.args[0]
    body = put.call_args.kwargs["data"]
    headers = put.call_args.kwargs["headers"]

    assert url == f"https://ntfy.sh/{FAKE_TOPIC}", url
    assert isinstance(body, bytes), type(body)
    assert body[:3] == JPEG_MAGIC, body[:8]
    assert headers["Filename"] == "20260820-143005.jpg", headers["Filename"]
    assert headers["Content-Type"] == "image/jpeg", headers["Content-Type"]
    assert headers["Message"], headers

    decoded = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == event.frame.shape, (decoded.shape, event.frame.shape)

    print(f"  PUT {url}")
    print(f"  body: {len(body)} bytes starting {body[:3]!r}, decodes back to {decoded.shape}")
    print(f"  headers: {headers}")


def check_snapshot_writes_a_readable_jpg() -> None:
    event = synthetic_event()
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_dir = Path(tmp) / "nested" / "snapshots"
        SnapshotNotifier(snapshot_dir).notify(event)

        written = sorted(snapshot_dir.glob("*.jpg"))
        assert len(written) == 1, written
        path = written[0]
        assert path.name == "20260820-143005-000000.jpg", path.name
        assert path.read_bytes()[:3] == JPEG_MAGIC, path.read_bytes()[:8]

        reloaded = cv2.imread(str(path))
        assert reloaded is not None, f"cv2.imread could not read {path}"
        assert reloaded.shape == event.frame.shape, (reloaded.shape, event.frame.shape)
        print(f"  wrote {path.name} ({path.stat().st_size} bytes)")
        print(f"  cv2.imread round-trip: {reloaded.shape} == {event.frame.shape}")


def config_with(ntfy_topic: str | None) -> Config:
    return Config(
        whep_url="https://example.invalid/whep",
        ntfy_topic=ntfy_topic,
        snapshot_dir=Path("/tmp/shots"),
        motion_cooldown_seconds=20.0,
        motion_area_fraction=0.005,
    )


def check_ntfy_absent_without_a_topic() -> None:
    without = [type(n).__name__ for n in build_notifiers(config_with(None))]
    with_topic = [type(n).__name__ for n in build_notifiers(config_with(FAKE_TOPIC))]

    assert "NtfyNotifier" not in without, without
    assert "NtfyNotifier" in with_topic, with_topic
    assert without == ["TerminalNotifier", "MacNotifier", "SnapshotNotifier"], without
    assert with_topic == [*without, "NtfyNotifier"], with_topic

    with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
        config, "load_dotenv", lambda *a, **k: None
    ):
        assert "NtfyNotifier" not in [
            type(n).__name__ for n in build_notifiers(Config.from_env())
        ]

    print(f"  NTFY_TOPIC unset: {without}")
    print(f"  NTFY_TOPIC set:   {with_topic}")


def check_dispatch_survives_a_failing_notifier() -> None:
    delivered: list[MotionEvent] = []

    class Exploding:
        def notify(self, event: MotionEvent) -> None:
            raise RuntimeError("ntfy is down")

    class Recording:
        def notify(self, event: MotionEvent) -> None:
            delivered.append(event)

    event = synthetic_event()
    asyncio.run(dispatch([Exploding(), Recording(), Exploding()], event))
    assert delivered == [event], delivered
    print(f"  2 of 3 notifiers raised, the third still delivered {len(delivered)} event")


def check_relative_location_resolves() -> None:
    endpoint = "https://spr.pawshotel.au/sd24/whep"
    resolved = urljoin(endpoint, "/sd24/whep/8f3a9c21-d7e6-4b05-9a11-000000000000")
    assert resolved == (
        "https://spr.pawshotel.au/sd24/whep/8f3a9c21-d7e6-4b05-9a11-000000000000"
    ), resolved
    print(f"  {endpoint} + relative Location -> {resolved}")


def check_close_is_idempotent_and_survives_a_failing_delete() -> None:
    async def close_twice(delete_raises: bool) -> int:
        stream = WhepStream("https://example.invalid/whep")
        stream._resource_url = "https://example.invalid/whep/session-1"
        with mock.patch.object(whep.requests, "delete") as delete:
            if delete_raises:
                delete.side_effect = RuntimeError("network down")
            await stream.close()
            await stream.close()
            return delete.call_count

    assert asyncio.run(close_twice(delete_raises=False)) == 1, "DELETE was not sent exactly once"
    assert asyncio.run(close_twice(delete_raises=True)) == 1, "failing DELETE was not attempted"
    print("  two close() calls issue exactly one DELETE, and a failing DELETE does not raise")


def check_ctrl_c_deletes_the_session() -> None:
    async def interrupt_mid_stream() -> None:
        stream = WhepStream("https://example.invalid/whep")
        async with stream:
            stream._resource_url = "https://example.invalid/whep/session-1"
            threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
            await asyncio.sleep(30)

    async def noop(self: WhepStream) -> None:
        pass

    with mock.patch.object(whep.requests, "delete") as delete, mock.patch.object(
        WhepStream, "connect", noop
    ):
        try:
            asyncio.run(interrupt_mid_stream())
            raise AssertionError("SIGINT did not interrupt the run")
        except KeyboardInterrupt:
            pass

    assert delete.call_count == 1, f"SIGINT left the session dangling ({delete.call_count})"
    print(f"  SIGINT mid-stream -> {delete.call_args} then KeyboardInterrupt")


CHECKS = [
    check_config_defaults,
    check_config_parses_strings_to_types,
    check_detector_fires_on_moving_rectangle,
    check_cooldown_suppresses_second_event,
    check_ntfy_builds_the_right_request,
    check_snapshot_writes_a_readable_jpg,
    check_ntfy_absent_without_a_topic,
    check_dispatch_survives_a_failing_notifier,
    check_relative_location_resolves,
    check_close_is_idempotent_and_survives_a_failing_delete,
    check_ctrl_c_deletes_the_session,
]


def main() -> None:
    for check in CHECKS:
        print(f"{check.__name__} ...")
        check()
        print("  OK\n")
    print(f"all {len(CHECKS)} checks passed")


if __name__ == "__main__":
    main()
