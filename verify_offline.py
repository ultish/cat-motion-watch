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
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock
from urllib.parse import urljoin

import cv2
import numpy as np

import config
import notify
import presence
import ptz
import viewmatch
import watch as watch_module
import whep
from config import Config
from framediff import changed_fraction, largest_change, mask_overlay, prepare
from motion import MotionDetector, MotionEvent
from occupancy import (
    BaselineSet,
    PositionCheck,
    OccupancyError,
    OccupancySweeper,
    SweepResult,
    baseline_path,
    load_baselines,
)
from ptz import PtzClient, PtzError
from notify import (
    Alert,
    HistoryNotifier,
    NtfyNotifier,
    SnapshotNotifier,
    TerminalNotifier,
)
from presence import PresenceDetector, PresenceEvent
from viewmatch import ViewWatcher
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
    assert cfg.presence_absent_timeout_seconds == 900.0, cfg.presence_absent_timeout_seconds
    assert cfg.presence_sweep_interval_seconds == 300.0, cfg.presence_sweep_interval_seconds
    assert cfg.presence_occupancy_area_fraction == 0.005, cfg.presence_occupancy_area_fraction
    assert cfg.presence_occupancy_min_solidity == 0.85, cfg.presence_occupancy_min_solidity
    assert cfg.baseline_dir == Path("./baselines"), cfg.baseline_dir
    assert cfg.history_url is None, cfg.history_url
    assert cfg.history_ingest_token is None, cfg.history_ingest_token
    assert cfg.ptz_origin == "https://sprlive.pawshotel.au", cfg.ptz_origin
    assert cfg.ptz_cam_id == "sd24", cfg.ptz_cam_id
    assert cfg.ptz_username is None, cfg.ptz_username
    assert cfg.ptz_password is None, cfg.ptz_password
    print(f"  defaults: {cfg}")


def check_config_parses_strings_to_types() -> None:
    env = {
        "WHEP_URL": "https://example.invalid/whep",
        "NTFY_TOPIC": "fake-topic-offline-only",
        "SNAPSHOT_DIR": "/tmp/shots",
        "MOTION_COOLDOWN_SECONDS": "2.5",
        "MOTION_AREA_FRACTION": "0.01",
        "PRESENCE_ABSENT_TIMEOUT_SECONDS": "90",
        "PRESENCE_SWEEP_INTERVAL_SECONDS": "120",
        "PRESENCE_OCCUPANCY_AREA_FRACTION": "0.02",
        "PRESENCE_OCCUPANCY_MIN_SOLIDITY": "0.7",
        "BASELINE_DIR": "/tmp/baselines",
        "HISTORY_URL": "https://cat-cam-history.example.workers.dev/",
        "HISTORY_INGEST_TOKEN": "test-ingest-token",
        "PTZ_ORIGIN": "https://sprlive.example.invalid/",
        "PTZ_CAM_ID": "sd99",
        "PTZ_USERNAME": "ptz-user",
        "PTZ_PASSWORD": "ptz-pass",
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
    assert isinstance(cfg.presence_absent_timeout_seconds, float), type(
        cfg.presence_absent_timeout_seconds
    )
    assert cfg.presence_absent_timeout_seconds == 90.0, cfg.presence_absent_timeout_seconds
    assert cfg.presence_sweep_interval_seconds == 120.0, cfg.presence_sweep_interval_seconds
    assert cfg.presence_occupancy_area_fraction == 0.02, cfg.presence_occupancy_area_fraction
    assert cfg.presence_occupancy_min_solidity == 0.7, cfg.presence_occupancy_min_solidity
    assert cfg.baseline_dir == Path("/tmp/baselines"), cfg.baseline_dir
    assert cfg.history_url == "https://cat-cam-history.example.workers.dev", cfg.history_url
    assert cfg.history_ingest_token == "test-ingest-token", cfg.history_ingest_token
    print(f"  parsed: cooldown={cfg.motion_cooldown_seconds!r} area={cfg.motion_area_fraction!r}")
    print(
        f"  parsed: absent_timeout={cfg.presence_absent_timeout_seconds!r}"
        f" sweep_interval={cfg.presence_sweep_interval_seconds!r}"
        f" occupancy_area={cfg.presence_occupancy_area_fraction!r}"
    )
    print(f"  parsed: history_url={cfg.history_url!r}")
    assert cfg.ptz_origin == "https://sprlive.example.invalid", cfg.ptz_origin
    assert cfg.ptz_cam_id == "sd99", cfg.ptz_cam_id
    assert cfg.ptz_username == "ptz-user", cfg.ptz_username
    assert cfg.ptz_password == "ptz-pass", cfg.ptz_password
    assert "***" in repr(cfg) and "ptz-pass" not in repr(cfg), repr(cfg)
    print(f"  parsed: ptz_origin={cfg.ptz_origin!r} cam={cfg.ptz_cam_id!r} user={cfg.ptz_username!r}")


def check_config_rejects_half_history() -> None:
    for env in (
        {"HISTORY_URL": "https://example.invalid"},
        {"HISTORY_INGEST_TOKEN": "token-only"},
    ):
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
            config, "load_dotenv", lambda *a, **k: None
        ):
            try:
                Config.from_env()
            except ValueError as error:
                assert "must be set together" in str(error), error
            else:
                raise AssertionError(f"accepted half-set history env {env}")
    print("  HISTORY_URL or HISTORY_INGEST_TOKEN alone raises")


def check_config_rejects_half_ptz() -> None:
    for env in (
        {"PTZ_USERNAME": "ptz-user"},
        {"PTZ_PASSWORD": "ptz-pass"},
    ):
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
            config, "load_dotenv", lambda *a, **k: None
        ):
            try:
                Config.from_env()
            except ValueError as error:
                assert "must be set together" in str(error), error
            else:
                raise AssertionError(f"accepted half-set ptz env {env}")
    print("  PTZ_USERNAME or PTZ_PASSWORD alone raises")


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


def check_event_frame_is_annotated_without_touching_the_source() -> None:
    detector = seeded_detector(cooldown_seconds=20.0)
    source = synthetic_frame(RECT)
    pristine = source.copy()
    event = detector.process(source)
    assert event is not None

    assert (source == pristine).all(), "process() drew on the caller's frame"

    x, y, w, h = event.bbox
    green = np.array([0, 255, 0], dtype=np.uint8)
    top_edge = event.frame[y, x : x + w]
    assert (top_edge == green).all(axis=1).any(), "no green box drawn on the event frame"

    marked = ((event.frame == green).all(axis=2)).sum()
    assert marked > 2 * (w + h), f"only {marked} green pixels, expected a full outline"
    assert event.describe() == f"{event.area_fraction:.2%} of frame moved", event.describe()

    print(f"  source frame untouched, event frame carries {marked} green pixels")
    print(f"  message drops the raw bbox: {event.describe()!r}")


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


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def check_motion_reference_reset_stops_a_post_sweep_false_alarm() -> None:
    # The camera does not come back from a sweep pointing exactly where it left.
    # Measured on the real camera: about 35px of pan per sweep, which against the
    # pre-sweep reference reads as 17% of the frame moving. Modelled here by
    # shifting the scene, since the offline checks carry no captured frames.
    scene = textured_frame()
    drifted = np.roll(scene, 35, axis=1)

    stale = seeded_detector(cooldown_seconds=0.0)
    for _ in range(10):
        stale.process(scene)
    without_reset = stale.process(drifted)

    fresh = seeded_detector(cooldown_seconds=0.0)
    for _ in range(10):
        fresh.process(scene)
    # What watch.py does the moment a sweep returns home.
    fresh.reset()
    first_back = fresh.process(drifted)
    second_back = fresh.process(drifted)

    assert without_reset is not None, "the drift model is too weak to fire at all"
    assert first_back is None, f"reset() did not suppress the false alarm: {first_back}"
    assert second_back is None, f"the reseeded reference still fired: {second_back}"
    print(f"  35px of return drift, stale reference: fires at {without_reset.area_fraction:.1%}")
    print(f"  same frames after reset():             {first_back} then {second_back}")


def sweep_of(seen: bool, complete: bool = True, positions: int = 6) -> SweepResult:
    """A sweep result with no camera and no image work behind it."""
    checks = tuple(
        PositionCheck(
            position=position,
            frame=synthetic_frame(RECT if seen else None),
            area_fraction=0.02 if seen else 0.0001,
            solidity=0.95 if seen else 0.4,
            occupied=seen,
        )
        for position in ptz.SWEEP_ORDER[:positions]
    )
    return SweepResult(checks=checks, complete=complete)


@contextmanager
def fake_presence(
    clock: FakeClock, absent_timeout_seconds: float = 900.0
) -> Iterator[PresenceDetector]:
    with mock.patch.object(presence.time, "monotonic", clock):
        yield PresenceDetector(absent_timeout_seconds=absent_timeout_seconds)


def check_one_empty_sweep_does_not_fire_an_alert() -> None:
    clock = FakeClock()
    with fake_presence(clock, absent_timeout_seconds=900.0) as detector:
        # Sweeps are 300s apart, so the first two empty ones fall short of the
        # 900s timeout. Firing on a single empty sweep is the exact failure this
        # guards: she is often just out of shot of all six angles for a while.
        events = []
        for _ in range(3):
            clock.advance(300.0)
            events.append(detector.record_sweep(sweep_of(seen=False)))

    assert events[:2] == [None, None], events[:2]
    assert events[2] is not None and events[2].kind == "cat_missing", events[2]
    assert events[2].absent_seconds == 900.0, events[2].absent_seconds
    print(f"  empty sweeps at 300s and 600s: {events[:2]}")
    print(f"  third at 900s: {events[2].title}: {events[2].describe()}")


def check_presence_fires_once_on_going_absent() -> None:
    clock = FakeClock()
    with fake_presence(clock, absent_timeout_seconds=900.0) as detector:
        clock.advance(901.0)
        events = [detector.record_sweep(sweep_of(seen=False))]
        for _ in range(50):
            clock.advance(300.0)
            events.append(detector.record_sweep(sweep_of(seen=False)))

    fired = [event for event in events if event is not None]
    assert len(fired) == 1, [event.kind for event in fired]
    assert events[0] is fired[0], "the event did not come from the timeout-crossing sweep"
    assert fired[0].kind == "cat_missing", fired[0].kind
    assert fired[0].absent_seconds == 901.0, fired[0].absent_seconds

    print(f"  51 empty sweeps over {901 + 50 * 300}s -> exactly {len(fired)} event")
    print(f"  {fired[0].title}: {fired[0].describe()}")


def check_presence_returns_promptly() -> None:
    clock = FakeClock()
    with fake_presence(clock, absent_timeout_seconds=900.0) as detector:
        clock.advance(901.0)
        missing = detector.record_sweep(sweep_of(seen=False))
        assert missing is not None and missing.kind == "cat_missing", missing

        clock.advance(4.0)
        returned = detector.record_sweep(sweep_of(seen=True))

    assert returned is not None, "the return did not fire, it waited for another timeout"
    assert returned.kind == "cat_returned", returned.kind
    assert returned.absent_seconds == 905.0, returned.absent_seconds
    assert "15m 05s" in returned.describe(), returned.describe()

    print(f"  {missing.title}: {missing.describe()}")
    print(f"  next sweep finds her -> {returned.title}: {returned.describe()}")


def check_a_sweep_cut_short_is_not_evidence_of_an_empty_enclosure() -> None:
    clock = FakeClock()
    with fake_presence(clock, absent_timeout_seconds=900.0) as detector:
        # A dropped stream aborts sweeps for an hour. None of them found her,
        # but none of them finished looking either, so none may fire an alert.
        aborted = []
        for _ in range(12):
            clock.advance(300.0)
            aborted.append(detector.record_sweep(sweep_of(seen=False, complete=False, positions=2)))
        assert detector.state is presence.PresenceState.PRESENT, detector.state

        # An aborted sweep that did find her is still good news and still counts.
        found = detector.record_sweep(sweep_of(seen=True, complete=False, positions=1))
        # Nothing at all captured is not a data point either way.
        nothing = detector.record_sweep(sweep_of(seen=False, complete=False, positions=0))

        clock.advance(901.0)
        finally_fired = detector.record_sweep(sweep_of(seen=False, complete=True))

    assert aborted == [None] * 12, aborted
    assert found is None and nothing is None, (found, nothing)
    assert finally_fired is not None and finally_fired.kind == "cat_missing", finally_fired
    assert finally_fired.absent_seconds == 901.0, finally_fired.absent_seconds
    print("  12 aborted empty sweeps over 3600s fired nothing, state stayed PRESENT")
    print(f"  one complete empty sweep 901s later -> {finally_fired.title}")


def check_presence_alert_carries_the_frame_she_was_most_visible_in() -> None:
    clock = FakeClock()
    checks = tuple(
        PositionCheck(
            position=position,
            frame=synthetic_frame(),
            area_fraction=fraction,
            solidity=0.95,
            occupied=fraction >= 0.005,
        )
        for position, fraction in zip(ptz.SWEEP_ORDER, [0.0, 0.001, 0.03, 0.002, 0.0, 0.004])
    )
    with fake_presence(clock) as detector:
        event = detector.record_sweep(SweepResult(checks=checks, complete=True))
    assert event is None, event

    with fake_presence(clock, absent_timeout_seconds=1.0) as detector:
        clock.advance(2.0)
        missing = detector.record_sweep(
            SweepResult(
                checks=tuple(c for c in checks if not c.occupied), complete=True
            )
        )

    assert missing is not None, "a complete empty sweep past the timeout fired nothing"
    assert missing.frame is checks[5].frame, "the alert did not carry the closest-call frame"
    closest = checks[5]
    print(f"  {closest.position} at {closest.area_fraction:.2%} was the closest call"
          f" of the empty sweep, and is the frame the alert carries")


def synthetic_event() -> MotionEvent:
    return MotionEvent(
        timestamp=datetime(2026, 8, 20, 14, 30, 5),
        frame=synthetic_frame(RECT),
        area_fraction=0.0368,
        bbox=RECT,
    )


def synthetic_presence_event() -> PresenceEvent:
    return PresenceEvent(
        timestamp=datetime(2026, 8, 20, 14, 35, 7),
        frame=synthetic_frame(),
        kind="cat_missing",
        absent_seconds=303.0,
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


def check_history_builds_the_right_request() -> None:
    event = synthetic_event()
    presence_event = synthetic_presence_event()
    origin = "https://cat-cam-history.example.workers.dev"
    token = "test-ingest-token"
    with mock.patch.object(notify.requests, "post") as post:
        post.return_value.json.return_value = {"key": "events/x.jpg", "evicted": 0}
        HistoryNotifier(origin, token).notify(event)
        HistoryNotifier(origin, token).notify(presence_event)

    assert post.call_count == 2, post.call_count
    motion_call, missing_call = post.call_args_list
    assert motion_call.args[0] == f"{origin}/ingest", motion_call.args[0]
    body = motion_call.kwargs["data"]
    headers = motion_call.kwargs["headers"]
    assert isinstance(body, bytes), type(body)
    assert body[:3] == JPEG_MAGIC, body[:8]
    assert headers["Authorization"] == f"Bearer {token}", headers["Authorization"]
    assert headers["Content-Type"] == "image/jpeg", headers["Content-Type"]
    assert headers["X-Alert-Kind"] == "motion", headers["X-Alert-Kind"]
    assert headers["X-Alert-Message"] == event.describe(), headers["X-Alert-Message"]
    assert headers["X-Alert-Timestamp"].startswith("2026-08-20T14:30:05"), headers[
        "X-Alert-Timestamp"
    ]
    assert missing_call.kwargs["headers"]["X-Alert-Kind"] == "cat_missing"

    decoded = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == event.frame.shape, (decoded.shape, event.frame.shape)
    print(f"  POST {motion_call.args[0]}")
    print(f"  motion kind={headers['X-Alert-Kind']} ts={headers['X-Alert-Timestamp']}")
    print(f"  presence kind={missing_call.kwargs['headers']['X-Alert-Kind']}")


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


def check_presence_event_satisfies_the_alert_protocol() -> None:
    alerts: list[Alert] = [synthetic_event(), synthetic_presence_event()]

    with tempfile.TemporaryDirectory() as tmp:
        snapshot_dir = Path(tmp) / "snapshots"
        notifiers = [
            TerminalNotifier(),
            SnapshotNotifier(snapshot_dir),
            NtfyNotifier(FAKE_TOPIC),
            HistoryNotifier("https://example.invalid", "token"),
        ]
        with mock.patch.object(notify.requests, "put") as put, mock.patch.object(
            notify.requests, "post"
        ) as post:
            post.return_value.json.return_value = {"key": "events/x.jpg", "evicted": 0}
            for alert in alerts:
                for notifier in notifiers:
                    notifier.notify(alert)
        written = sorted(path.name for path in snapshot_dir.glob("*.jpg"))

    assert put.call_count == 2, put.call_count
    assert post.call_count == 2, post.call_count
    assert [call.kwargs["headers"]["X-Alert-Kind"] for call in post.call_args_list] == [
        "motion",
        "cat_missing",
    ]
    headers = [call.kwargs["headers"] for call in put.call_args_list]
    assert [header["Title"] for header in headers] == ["Cat motion", "Cat missing"], headers
    assert [header["Message"] for header in headers] == [a.describe() for a in alerts], headers
    assert headers[1]["Message"] == (
        "no change from the empty baseline at any position for 5m 03s"
    ), headers[1]
    assert written == ["20260820-143005-000000.jpg", "20260820-143507-000000.jpg"], written

    print(f"  one notifier stack, no branching, drove {[type(a).__name__ for a in alerts]}")
    print(f"  snapshots: {written}")


def config_with(
    ntfy_topic: str | None,
    history_url: str | None = None,
    history_ingest_token: str | None = None,
) -> Config:
    return Config(
        whep_url="https://example.invalid/whep",
        ntfy_topic=ntfy_topic,
        snapshot_dir=Path("/tmp/shots"),
        motion_cooldown_seconds=20.0,
        motion_area_fraction=0.005,
        presence_absent_timeout_seconds=900.0,
        presence_sweep_interval_seconds=300.0,
        presence_occupancy_area_fraction=0.005,
        presence_occupancy_min_solidity=0.85,
        baseline_dir=Path("/tmp/baselines-does-not-exist"),
        history_url=history_url,
        history_ingest_token=history_ingest_token,
        ptz_origin="https://sprlive.pawshotel.au",
        ptz_cam_id="sd24",
        ptz_username=None,
        ptz_password=None,
    )


def check_ntfy_absent_without_a_topic() -> None:
    without = [type(n).__name__ for n in build_notifiers(config_with(None))]
    with_topic = [type(n).__name__ for n in build_notifiers(config_with(FAKE_TOPIC))]

    assert "NtfyNotifier" not in without, without
    assert "NtfyNotifier" in with_topic, with_topic
    assert without == ["TerminalNotifier", "SnapshotNotifier"], without
    assert with_topic == [*without, "NtfyNotifier"], with_topic

    with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
        config, "load_dotenv", lambda *a, **k: None
    ):
        assert "NtfyNotifier" not in [
            type(n).__name__ for n in build_notifiers(Config.from_env())
        ]

    print(f"  NTFY_TOPIC unset: {without}")
    print(f"  NTFY_TOPIC set:   {with_topic}")


def check_history_absent_without_url() -> None:
    without = [type(n).__name__ for n in build_notifiers(config_with(None))]
    with_history = [
        type(n).__name__
        for n in build_notifiers(
            config_with(
                None,
                history_url="https://example.invalid",
                history_ingest_token="token",
            )
        )
    ]

    assert "HistoryNotifier" not in without, without
    assert "HistoryNotifier" in with_history, with_history
    assert without == ["TerminalNotifier", "SnapshotNotifier"], without
    assert with_history == [*without, "HistoryNotifier"], with_history
    print(f"  history unset: {without}")
    print(f"  history set:   {with_history}")


def check_dispatch_survives_a_failing_notifier() -> None:
    delivered: list[Alert] = []

    class Exploding:
        def notify(self, alert: Alert) -> None:
            raise RuntimeError("ntfy is down")

    class Recording:
        def notify(self, alert: Alert) -> None:
            delivered.append(alert)

    event = synthetic_event()
    asyncio.run(dispatch([Exploding(), Recording(), Exploding()], event))
    assert delivered == [event], delivered
    print(f"  2 of 3 notifiers raised, the third still delivered {len(delivered)} event")


def _ptz_session(logged_in: bool = True, nonce: str = "abc123def0") -> mock.Mock:
    session = mock.Mock()
    session.cookies.keys.return_value = (
        ["wordpress_logged_in_deadbeef"] if logged_in else ["wordpress_test_cookie"]
    )
    login_page = mock.Mock(text="", url="https://sprlive.example.invalid/wp-login.php")
    after_login = mock.Mock(
        text="",
        url=(
            "https://sprlive.example.invalid/my-camera/"
            if logged_in
            else "https://sprlive.example.invalid/wp-login.php"
        ),
    )
    camera = mock.Mock(
        text=f'var CAM_ID = "sd24";\nvar PTZ_NONCE = "{nonce}";',
        url="https://sprlive.example.invalid/my-camera/",
    )
    ptz = mock.Mock()
    ptz.json.return_value = {"ok": True}
    ptz.raise_for_status.return_value = None

    def get(url: str, **kwargs: Any) -> mock.Mock:
        if url.endswith("/wp-login.php"):
            return login_page
        return camera

    def post(url: str, **kwargs: Any) -> mock.Mock:
        if url.endswith("/wp-login.php"):
            return after_login
        return ptz

    session.get.side_effect = get
    session.post.side_effect = post
    return session


def check_ptz_login_then_move() -> None:
    session = _ptz_session()
    client = PtzClient(
        origin="https://sprlive.example.invalid",
        cam_id="sd24",
        username="ptz-user",
        password="ptz-pass",
        session=session,
    )
    client.move("down")

    assert session.get.call_count == 2, session.get.call_args_list
    login_post = session.post.call_args_list[0]
    assert login_post.args[0] == "https://sprlive.example.invalid/wp-login.php"
    assert login_post.kwargs["data"]["log"] == "ptz-user"
    assert login_post.kwargs["data"]["pwd"] == "ptz-pass"
    assert login_post.kwargs["data"]["redirect_to"].endswith("/my-camera/")

    ptz_post = session.post.call_args_list[1]
    assert ptz_post.args[0] == "https://sprlive.example.invalid/wp-json/paws/v1/ptz"
    assert ptz_post.kwargs["json"] == {"cam_id": "sd24", "direction": "down"}
    assert ptz_post.kwargs["headers"]["X-WP-Nonce"] == "abc123def0"
    print(f"  login POST then PTZ POST {ptz_post.kwargs['json']}")


def check_ptz_rejects_bad_direction_and_failed_login() -> None:
    session = _ptz_session()
    client = PtzClient(
        origin="https://sprlive.example.invalid",
        cam_id="sd24",
        username="ptz-user",
        password="ptz-pass",
        session=session,
    )
    try:
        client.move("diagonal")
    except ValueError as error:
        assert "direction" in str(error), error
    else:
        raise AssertionError("accepted an unknown direction")
    assert session.post.call_count == 0, "bad direction must not hit the network"

    failed = _ptz_session(logged_in=False)
    broken = PtzClient(
        origin="https://sprlive.example.invalid",
        cam_id="sd24",
        username="ptz-user",
        password="wrong",
        session=failed,
    )
    try:
        broken.login()
    except PtzError as error:
        assert "login failed" in str(error), error
    else:
        raise AssertionError("failed login did not raise")
    print("  unknown direction raises locally; failed login raises PtzError")


def textured_frame() -> np.ndarray:
    """A frame with real structure in it, not a flat fill.

    A flat background makes the occupancy diff look better than it is: anything
    at all stands out against it. Wood grain, pegboard holes and mesh are what
    this camera actually sees, so the check runs against noise of that order.
    """
    rng = np.random.default_rng(20260821)
    frame = rng.integers(60, 180, (FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    return cv2.GaussianBlur(frame, (9, 9), 0)


def check_solidity_ranks_a_filled_blob_over_a_bigger_sparse_one() -> None:
    """The property the occupancy gate rests on, with the shapes built to order.

    Real camera drift is not simulated here and cannot be: a shifted synthetic
    scene ghosts nothing like a shifted real one, because regular grids and
    random noise both misbehave, in opposite directions. What is checkable
    offline is the ranking itself, so the comb below is deliberately larger in
    area than the patch and deliberately mostly holes. The real drift numbers
    are in the README, measured against real baselines.
    """
    base = textured_frame()
    reference = mask_overlay(prepare(base))

    comb = base.copy()
    cv2.line(comb, (400, 300), (800, 300), (20, 20, 20), 7)
    for x in range(400, 801, 50):
        cv2.line(comb, (x, 300), (x, 560), (20, 20, 20), 7)

    patch = base.copy()
    patch[300:450, 500:700] = 20

    sparse = largest_change(mask_overlay(prepare(comb)), reference)
    filled = largest_change(mask_overlay(prepare(patch)), reference)
    assert sparse is not None and filled is not None

    assert sparse.area_fraction > filled.area_fraction, (
        "the sparse shape was meant to be the bigger one",
        sparse.area_fraction, filled.area_fraction,
    )
    assert filled.solidity > 0.9, filled.solidity
    assert sparse.solidity < 0.5, sparse.solidity
    assert 0.0 <= sparse.solidity <= 1.0 and 0.0 <= filled.solidity <= 1.0

    print(f"  comb:  area={sparse.area_fraction:.4f} solidity={sparse.solidity:.3f}")
    print(f"  patch: area={filled.area_fraction:.4f} solidity={filled.solidity:.3f}")
    print("  area alone ranks the comb first; solidity ranks the patch first")


def enclosure_frame() -> np.ndarray:
    """A scene with structure at the scale the real enclosure has it.

    `textured_frame` is blurred noise, which is the right model for a noise floor
    and the wrong one for a camera move: shift blurred noise and it still matches
    itself almost exactly, so a reposition through it measures zero. What makes a
    real reposition visible is large-scale structure, and what fragments it into
    many contours is the enclosure's vertical mullions. Both are here.
    """
    rng = np.random.default_rng(20260821)
    frame = rng.integers(70, 110, (FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    for x, value in ((0, 210), (300, 120), (720, 90), (1010, 45)):
        frame[:, x : x + 290] = value
    for y, value in ((150, 200), (430, 60), (640, 175)):
        frame[y : y + 70, :] = value
    for x in range(60, FRAME_WIDTH, 165):
        frame[:, x : x + 26] = 25
    return cv2.GaussianBlur(frame, (9, 9), 0)


def check_total_changed_area_survives_a_fragmented_difference() -> None:
    """Why a reposition is measured in total area and not in one blob.

    When the camera moves, the difference does not arrive as one shape: the
    mullions cut it into many contours and the largest is only a slice. How big
    a slice depends on what the new view happens to contain, so `largest_change`
    under-reports a reposition by an unpredictable amount. Measured on the real
    frames, six one-tap repositions span 13.7% to 71.9% by largest blob and
    38.6% to 67.2% by total area.

    The 1200px case below is the offline version of that 13.7% frame, and it is
    worse: the largest blob lands at about 5%, inside the range a real cat
    occupies, so no threshold on that number can separate the two populations.
    """
    reference = mask_overlay(prepare(enclosure_frame()))
    rows = []
    for pixels in (300, 600, 900, 1200):
        gray = mask_overlay(prepare(np.roll(enclosure_frame(), pixels, axis=1)))
        change = largest_change(gray, reference)
        assert change is not None
        rows.append((pixels, change.area_fraction, changed_fraction(gray, reference)))

    worst_largest = min(row[1] for row in rows)
    worst_total = min(row[2] for row in rows)
    assert worst_largest < 0.08, (
        "the model no longer reproduces a reposition hiding inside the cat range",
        worst_largest,
    )
    assert worst_total > 0.40, worst_total

    blob = enclosure_frame()
    blob[300:520, 500:660] = 20
    blob_gray = mask_overlay(prepare(blob))
    blob_change = largest_change(blob_gray, reference)
    assert blob_change is not None
    blob_total = changed_fraction(blob_gray, reference)
    assert blob_total < 0.08, blob_total

    for pixels, largest, total in rows:
        print(f"  reposition {pixels:5}px  largest={largest:6.2%}  total={total:6.2%}")
    print(f"  cat-sized blob      largest={blob_change.area_fraction:6.2%} "
          f" total={blob_total:6.2%}")
    print(f"  largest blob overlaps the cat at {worst_largest:.2%}; "
          f"total area never drops below {worst_total:.2%}")


def _watcher(tmp: Path, clock: FakeClock) -> ViewWatcher:
    return ViewWatcher(
        baseline_path=tmp / "baseline.jpg",
        reposition_fraction=0.25,
        reposition_hold_seconds=2.0,
        settle_seconds=60.0,
        differs_area_fraction=0.02,
        differs_hold_seconds=120.0,
        clock=clock,
    )


def _repositioned(scene: np.ndarray, pixels: int = 300) -> np.ndarray:
    """A whole-scene displacement, which is what a PTZ tap looks like."""
    return np.roll(scene, pixels, axis=1)



def _cat_sized(scene: np.ndarray) -> np.ndarray:
    """One blob of about 3% of frame, inside the 0.5 to 8% measured on the real cat."""
    changed = scene.copy()
    changed[300:520, 500:660] = 20
    return changed


def check_first_run_adopts_what_is_in_frame_and_persists_it() -> None:
    scene = enclosure_frame()
    clock = FakeClock()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "baseline.jpg"
        watcher = _watcher(Path(tmp), clock)
        assert not watcher.has_baseline

        first = watcher.process(scene)
        assert first is not None and first.kind == "view_rebaselined", first
        assert path.is_file(), "the new baseline was not written to disk"
        assert not list(Path(tmp).glob(".*")), "the atomic write left its temp file"

        clock.advance(1.0)
        assert watcher.process(scene) is None, "it rebaselined twice on the same view"

        reborn = _watcher(Path(tmp), FakeClock())
        assert reborn.has_baseline, "the persisted baseline did not load"
        assert reborn.process(scene) is None, (
            "a restart rebaselined instead of reusing the file it just loaded"
        )
        assert reborn.state is viewmatch.ViewState.MATCHES

    print(f"  first frame -> {first.kind}, {path.name} written atomically")
    print("  a fresh ViewWatcher over the same file matches without rebaselining")


def check_a_cat_sized_change_is_never_read_as_the_camera_moving() -> None:
    scene = enclosure_frame()
    clock = FakeClock()
    with tempfile.TemporaryDirectory() as tmp:
        watcher = _watcher(Path(tmp), clock)
        watcher.process(scene)

        moved = _cat_sized(scene)
        area = changed_fraction(mask_overlay(prepare(moved)), mask_overlay(prepare(scene)))
        events = []
        for _ in range(200):
            clock.advance(1.0)
            event = watcher.process(moved)
            if event is not None:
                events.append(event)

        assert watcher.state is viewmatch.ViewState.DIFFERS, watcher.state
        assert [e.kind for e in events] == ["view_differs"], [e.kind for e in events]
        assert events[0].held_seconds >= 120.0, events[0].held_seconds

        clock.advance(1.0)
        back = None
        for _ in range(200):
            clock.advance(1.0)
            back = watcher.process(scene) or back
        assert back is not None and back.kind == "view_matches", back

    assert area < 0.25, f"the cat model is reposition-sized, so it proves nothing: {area}"
    print(f"  a {area:.2%} change never entered REPOSITIONING over 200 frames")
    print(f"  it fired {events[0].kind} once, then {back.kind} once, not per frame")


def check_a_reposition_waits_out_the_settle_timer_then_rebaselines() -> None:
    scene = enclosure_frame()
    clock = FakeClock()
    with tempfile.TemporaryDirectory() as tmp:
        watcher = _watcher(Path(tmp), clock)
        watcher.process(scene)

        moved = _repositioned(scene)
        assert watcher.process(moved) is None, "one frame was enough, the hold is not held"
        clock.advance(2.5)
        assert watcher.process(moved) is None
        assert watcher.state is viewmatch.ViewState.REPOSITIONING, watcher.state

        # Somebody is still nudging it: each new view restarts the quiet period.
        for step in range(3):
            clock.advance(40.0)
            assert watcher.process(_repositioned(scene, 300 + 300 * (step + 1))) is None

        moved_again = _repositioned(scene, 1200)
        clock.advance(59.0)
        assert watcher.process(moved_again) is None, "it settled before the timer elapsed"
        clock.advance(2.0)
        settled = watcher.process(moved_again)

        assert settled is not None and settled.kind == "view_rebaselined", settled
        assert watcher.state is viewmatch.ViewState.MATCHES
        assert cv2.imread(str(Path(tmp) / "baseline.jpg")) is not None
        clock.advance(1.0)
        assert watcher.process(moved_again) is None, "the adopted view does not match itself"

    print("  one big frame is ignored; 2s of it enters REPOSITIONING")
    print("  3 further nudges each reset the 60s timer, 59s in it had not settled")
    print(f"  61s quiet -> {settled.kind}, and the new view then matches")


def check_view_event_satisfies_the_alert_protocol() -> None:
    events = [
        viewmatch.ViewEvent(
            timestamp=datetime(2026, 8, 21, 14, 30, 5),
            frame=synthetic_frame(RECT),
            kind=kind,
            area_fraction=0.031,
            held_seconds=180.0,
        )
        for kind in ("view_rebaselined", "view_differs", "view_matches")
    ]
    alerts: list[Alert] = list(events)

    with mock.patch.object(notify.requests, "put") as put:
        for alert in alerts:
            NtfyNotifier(FAKE_TOPIC).notify(alert)

    headers = [call.kwargs["headers"] for call in put.call_args_list]
    assert [h["Title"] for h in headers] == [
        "Camera view reset", "View no longer matches", "View matches again",
    ], headers
    assert [h["Message"] for h in headers] == [a.describe() for a in alerts]
    assert headers[0]["Message"] == (
        "camera view reset, new baseline captured after 3m 00s settling"
    ), headers[0]
    assert "cat" not in " ".join(h["Message"] for h in headers).lower(), (
        "the wording claims presence detection, which this is not", headers,
    )
    for call in put.call_args_list:
        assert call.kwargs["data"].startswith(JPEG_MAGIC)

    for header in headers:
        print(f"  {header['Title']}: {header['Message']}")


def _sweeper_over(
    baseline: np.ndarray,
    min_area_fraction: float = 0.005,
    min_solidity: float = 0.85,
):
    grays = {p: mask_overlay(prepare(baseline)) for p in ptz.SWEEP_ORDER}
    return OccupancySweeper(
        ptz=mock.Mock(), baselines=BaselineSet(grays=grays),
        min_area_fraction=min_area_fraction,
        min_solidity=min_solidity,
    )


def check_occupancy_tells_a_matching_frame_from_a_changed_one() -> None:
    baseline = textured_frame()
    sweeper = _sweeper_over(baseline)

    # A JPEG round trip is what a real baseline goes through on its way to disk,
    # so the "unchanged" case has to survive that loss, not just compare a frame
    # against itself in memory.
    encoded = cv2.imdecode(
        np.frombuffer(cv2.imencode(".jpg", baseline)[1].tobytes(), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    occupied_frame = baseline.copy()
    occupied_frame[300:450, 500:700] = 20

    unchanged = sweeper.check_frame("home", encoded)
    changed = sweeper.check_frame("home", occupied_frame)

    assert not unchanged.occupied, f"a baseline round trip read as occupied: {unchanged}"
    assert changed.occupied, f"a 150x200 dark patch read as empty: {changed}"
    assert changed.area_fraction > unchanged.area_fraction * 10 + 0.004, (
        unchanged.area_fraction, changed.area_fraction,
    )
    print(f"  baseline through JPEG: {unchanged.area_fraction:.5f} -> occupied={unchanged.occupied}")
    print(f"  200x150 patch added:   {changed.area_fraction:.5f} -> occupied={changed.occupied}")


def check_occupancy_needs_area_and_solidity_together() -> None:
    """A big sparse change is not a cat, however much of the frame it covers."""
    baseline = textured_frame()
    sweeper = _sweeper_over(baseline)

    sparse = baseline.copy()
    cv2.line(sparse, (400, 300), (800, 300), (20, 20, 20), 7)
    for x in range(400, 801, 50):
        cv2.line(sparse, (x, 300), (x, 560), (20, 20, 20), 7)

    solid = baseline.copy()
    solid[300:450, 500:700] = 20

    scattered = sweeper.check_frame("home", sparse)
    blob = sweeper.check_frame("home", solid)

    assert scattered.area_fraction > blob.area_fraction, (
        "the sparse frame was meant to change more of the frame",
        scattered.area_fraction, blob.area_fraction,
    )
    assert scattered.area_fraction >= 0.005, scattered.area_fraction
    assert not scattered.occupied, f"a sparse change read as a cat: {scattered}"
    assert blob.occupied, f"a solid cat-sized blob read as empty: {blob}"

    # Same frame, solidity gate opened up: it is the gate doing the work above,
    # not the area threshold quietly rejecting it for some other reason.
    permissive = _sweeper_over(baseline, min_solidity=0.0).check_frame("home", sparse)
    assert permissive.occupied, permissive

    print(f"  sparse: area={scattered.area_fraction:.4f} solidity={scattered.solidity:.3f}"
          f" -> occupied={scattered.occupied}")
    print(f"  solid:  area={blob.area_fraction:.4f} solidity={blob.solidity:.3f}"
          f" -> occupied={blob.occupied}")
    print("  the same sparse frame at min_solidity=0.0 reads occupied, so the gate is the cause")


def check_occupancy_ignores_the_burnt_in_timestamp() -> None:
    baseline = textured_frame()
    sweeper = _sweeper_over(baseline)

    # The camera burns a clock into the top-left corner. Against a baseline shot
    # hours earlier every digit differs at once, so without the mask this frame
    # would report the enclosure occupied every single sweep, forever.
    ticked = baseline.copy()
    ticked[0:34, 8:460] = 255

    check = sweeper.check_frame("home", ticked)
    unmasked = largest_change(prepare(ticked), prepare(baseline))

    assert not check.occupied, f"the clock overlay read as a cat: {check}"
    assert check.area_fraction == 0.0, check.area_fraction
    assert unmasked is not None and unmasked.area_fraction >= 0.005, unmasked
    print(f"  whole clock band changed: masked {check.area_fraction:.5f} (occupied="
          f"{check.occupied}), unmasked would have been {unmasked.area_fraction:.5f}")


def check_sweep_result_reports_where_she_was_found() -> None:
    baseline = textured_frame()
    sweeper = _sweeper_over(baseline)

    frames = {position: baseline.copy() for position in ptz.SWEEP_ORDER}
    frames["down2"][300:450, 500:700] = 20
    checks = tuple(sweeper.check_frame(p, f) for p, f in frames.items())
    found = SweepResult(checks=checks, complete=True)
    empty = SweepResult(
        checks=tuple(sweeper.check_frame(p, baseline.copy()) for p in ptz.SWEEP_ORDER),
        complete=True,
    )

    assert found.seen and found.occupied_positions == ("down2",), found.occupied_positions
    assert not empty.seen, empty.describe()
    assert found.best_frame is frames["down2"], "the alert frame is not the one she is in"
    print(f"  cat composited at down2 only -> seen={found.seen} at {found.occupied_positions}")
    print(f"  all six matching baseline    -> seen={empty.seen} ({empty.describe()})")


def check_baselines_load_and_report_what_is_missing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "baselines"
        assert load_baselines(directory).missing == ptz.SWEEP_ORDER, "an absent dir looked complete"

        directory.mkdir(parents=True)
        for position in ("home", "up1", "down1"):
            cv2.imwrite(str(baseline_path(directory, position)), textured_frame())
        partial = load_baselines(directory)

        assert not partial.complete, partial.missing
        assert partial.missing == ("down2", "left1", "right1"), partial.missing
        try:
            OccupancySweeper(
                mock.Mock(), partial, min_area_fraction=0.005, min_solidity=0.85
            )
        except OccupancyError as error:
            assert "down2" in str(error), error
        else:
            raise AssertionError("a sweeper was built on an incomplete baseline set")

        for position in partial.missing:
            cv2.imwrite(str(baseline_path(directory, position)), textured_frame())
        assert load_baselines(directory).complete, load_baselines(directory).missing

    print("  empty dir -> all 6 missing; 3 of 6 -> refuses to build a sweeper; 6 of 6 -> complete")


def _recording_client() -> tuple[PtzClient, list[str]]:
    """A client whose move() records the direction instead of sending it."""
    issued: list[str] = []
    client = PtzClient(
        origin="https://sprlive.example.invalid",
        cam_id="sd24",
        username="ptz-user",
        password="ptz-pass",
        session=mock.Mock(),
    )
    client.move = lambda direction: issued.append(direction)  # type: ignore[method-assign]
    return client, issued


def check_goto_issues_the_exact_inverse_tap_sequence() -> None:
    journeys = [
        ("home", "up1", ["up"]),
        ("home", "down2", ["down", "down"]),
        ("down2", "home", ["up", "up"]),
        ("up1", "down2", ["down", "down", "down"]),
        ("left1", "right1", ["right", "right"]),
        ("left1", "down2", ["right", "down", "down"]),
        ("right1", "up1", ["left", "up"]),
        ("down2", "left1", ["left", "up", "up"]),
        ("home", "home", []),
    ]

    for start, target, expected in journeys:
        client, issued = _recording_client()
        client.goto(start)
        issued.clear()
        client.goto(target)

        assert issued == expected, f"{start}->{target}: {issued} != {expected}"
        assert client.offset == ptz.POSITIONS[target], (client.offset, target)
        print(f"  {start:>6} -> {target:<6} {issued}")

    # Two full sweeps back to back must land on exactly the home offset, or the
    # tracked position has drifted and every later sweep points somewhere else.
    client, issued = _recording_client()
    for _ in range(2):
        for position in ptz.SWEEP_ORDER:
            client.goto(position)
        client.goto("home")
    assert client.offset == (0, 0), client.offset
    assert len(issued) == 20, len(issued)
    print(f"  two full sweeps: {len(issued)} taps, ending at offset {client.offset}")


def check_goto_refuses_a_position_off_the_calibrated_table() -> None:
    client, issued = _recording_client()
    for unsafe in ("down3", "up2", "left2", "diagonal", ""):
        try:
            client.goto(unsafe)
        except ValueError as error:
            assert "position" in str(error), error
        else:
            raise AssertionError(f"accepted {unsafe!r}, which is not calibrated")

    assert issued == [], f"an unknown position still moved the camera: {issued}"
    assert client.offset == (0, 0), client.offset

    # Every route between two safe positions must stay inside the calibrated box,
    # or a mid-route tap could hit a stop and silently desync the counter.
    pans = [pan for pan, _ in ptz.POSITIONS.values()]
    tilts = [tilt for _, tilt in ptz.POSITIONS.values()]
    assert (min(pans), max(pans)) == (-1, 1), pans
    assert (min(tilts), max(tilts)) == (-2, 1), tilts
    print(f"  rejected 5 uncalibrated names without moving; pan {min(pans)}..{max(pans)},"
          f" tilt {min(tilts)}..{max(tilts)}")


def check_frames_ends_cleanly_when_the_track_drops() -> None:
    class DroppingTrack:
        def __init__(self, good: int) -> None:
            self.remaining = good

        async def recv(self) -> SimpleNamespace:
            if self.remaining == 0:
                raise whep.MediaStreamError("Connection closed")
            self.remaining -= 1
            return SimpleNamespace(to_ndarray=lambda format: synthetic_frame())

    async def drain() -> int:
        stream = WhepStream("https://example.invalid/whep")
        stream._track = DroppingTrack(good=3)
        return len([frame async for frame in stream.frames()])

    delivered = asyncio.run(drain())
    assert delivered == 3, f"expected the 3 good frames, got {delivered}"
    print(f"  {delivered} frames delivered, then the drop ended the iterator")
    print("  MediaStreamError no longer escapes as an unhandled traceback")


def check_watch_reconnects_and_keeps_the_same_detectors() -> None:
    sessions: list[tuple[int, int]] = []
    slept: list[float] = []

    async def fake_session(cfg, detector, presence_detector, sweeper, notifiers) -> None:
        sessions.append((id(detector), id(presence_detector)))
        if len(sessions) == 3:
            raise KeyboardInterrupt


    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    with mock.patch.object(watch_module, "stream_session", fake_session), mock.patch.object(
        watch_module.asyncio, "sleep", fake_sleep
    ):
        try:
            asyncio.run(watch_module.watch(config_with(None)))
        except KeyboardInterrupt:
            pass

    assert len(sessions) == 3, f"did not reconnect: {len(sessions)} session(s)"
    assert len(set(sessions)) == 1, f"detectors were rebuilt across reconnects: {sessions}"
    assert slept == [watch_module.RECONNECT_DELAY_SECONDS] * 2, slept

    print(f"  a dropped session reconnected {len(sessions)} times, sleeping {slept}")
    print("  same MotionDetector and PresenceDetector objects every time, so the")
    print("  absence clock counts through the outage instead of restarting")


def check_a_sweep_pulls_from_the_one_live_stream_and_motion_skips_those_frames() -> None:
    """The whole asyncio seam, without a camera.

    A sweep calls anext() on the same generator the outer `async for` is already
    driving. If that were reentrant or opened a second connection this would be
    the check that caught it.
    """
    served = 0
    seen_by_motion: list[int] = []
    moves: list[str] = []
    resets = 0

    class CountingTrack:
        async def recv(self) -> SimpleNamespace:
            nonlocal served
            served += 1
            if served > 400:
                raise whep.MediaStreamError("Connection closed")
            return SimpleNamespace(to_ndarray=lambda format, n=served: n)

    class RecordingDetector:
        def process(self, frame: int) -> None:
            seen_by_motion.append(frame)
            return None

        def reset(self) -> None:
            nonlocal resets
            resets += 1

    class RecordingPtz:
        def goto(self, position: str) -> None:
            moves.append(position)

    stream = WhepStream("https://example.invalid/whep")
    stream._track = CountingTrack()

    async def drive() -> None:
        sweeper = OccupancySweeper(
            ptz=RecordingPtz(),
            baselines=BaselineSet(grays={p: None for p in ptz.SWEEP_ORDER}),
            min_area_fraction=0.005,
            min_solidity=0.85,
            settle_seconds=0.0,
        )
        sweeper.check_frame = lambda position, frame: PositionCheck(
            position, frame, 0.0, 0.0, False
        )
        detector = RecordingDetector()
        cfg = config_with(None)
        # Zero interval sweeps on every pass, so the alternation between loop
        # frames and swept frames is visible instead of having to be waited for.
        object.__setattr__(cfg, "presence_sweep_interval_seconds", 0.0)

        with mock.patch.object(WhepStream, "connect", lambda self: asyncio.sleep(0)), \
             mock.patch.object(WhepStream, "close", lambda self: asyncio.sleep(0)), \
             mock.patch.object(watch_module, "WhepStream", lambda url: stream):
            await watch_module.stream_session(
                cfg, detector, PresenceDetector(900.0), sweeper, []
            )

    async def run() -> None:
        try:
            await asyncio.wait_for(drive(), timeout=20)
        except (StopAsyncIteration, RuntimeError):
            pass

    asyncio.run(run())

    swept = [f for f in range(1, served + 1) if f not in seen_by_motion]
    assert moves[:7] == [*ptz.SWEEP_ORDER, "home"], moves[:7]
    assert resets >= 1, "the motion reference was never reset after a sweep"
    assert swept, "the sweep consumed no frames of its own"
    assert not set(swept) & set(seen_by_motion), "a swept frame reached motion detection"
    assert served == len(seen_by_motion) + len(swept), (served, len(seen_by_motion))

    print(f"  one stream served {served} frames: {len(seen_by_motion)} to motion,"
          f" {len(swept)} consumed by sweeps")
    print(f"  sweep visited {moves[:7]}, motion reference reset {resets}x")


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
    check_config_rejects_half_history,
    check_config_rejects_half_ptz,
    check_detector_fires_on_moving_rectangle,
    check_event_frame_is_annotated_without_touching_the_source,
    check_cooldown_suppresses_second_event,
    check_motion_reference_reset_stops_a_post_sweep_false_alarm,
    check_one_empty_sweep_does_not_fire_an_alert,
    check_presence_fires_once_on_going_absent,
    check_presence_returns_promptly,
    check_a_sweep_cut_short_is_not_evidence_of_an_empty_enclosure,
    check_presence_alert_carries_the_frame_she_was_most_visible_in,
    check_ntfy_builds_the_right_request,
    check_history_builds_the_right_request,
    check_snapshot_writes_a_readable_jpg,
    check_presence_event_satisfies_the_alert_protocol,
    check_ntfy_absent_without_a_topic,
    check_history_absent_without_url,
    check_dispatch_survives_a_failing_notifier,
    check_ptz_login_then_move,
    check_ptz_rejects_bad_direction_and_failed_login,
    check_solidity_ranks_a_filled_blob_over_a_bigger_sparse_one,
    check_total_changed_area_survives_a_fragmented_difference,
    check_first_run_adopts_what_is_in_frame_and_persists_it,
    check_a_cat_sized_change_is_never_read_as_the_camera_moving,
    check_a_reposition_waits_out_the_settle_timer_then_rebaselines,
    check_view_event_satisfies_the_alert_protocol,
    check_occupancy_tells_a_matching_frame_from_a_changed_one,
    check_occupancy_needs_area_and_solidity_together,
    check_occupancy_ignores_the_burnt_in_timestamp,
    check_sweep_result_reports_where_she_was_found,
    check_baselines_load_and_report_what_is_missing,
    check_goto_issues_the_exact_inverse_tap_sequence,
    check_goto_refuses_a_position_off_the_calibrated_table,
    check_frames_ends_cleanly_when_the_track_drops,
    check_watch_reconnects_and_keeps_the_same_detectors,
    check_a_sweep_pulls_from_the_one_live_stream_and_motion_skips_those_frames,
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
