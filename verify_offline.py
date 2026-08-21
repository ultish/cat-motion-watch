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
from types import SimpleNamespace
from typing import Any
from unittest import mock
from urllib.parse import urljoin

import av
import cv2
import numpy as np
from aiortc.codecs.h264 import H264Decoder
from aiortc.jitterbuffer import JitterFrame

import config
import hwdecode
import notify
import viewmatch
import watch as watch_module
import whep
from config import Config
from framediff import changed_fraction, largest_change, mask_overlay, prepare
from motion import MotionDetector, MotionEvent
from ptz import PtzClient, PtzError
from notify import (
    Alert,
    HistoryNotifier,
    NtfyNotifier,
    SnapshotNotifier,
    TerminalNotifier,
)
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
    assert cfg.view_reposition_fraction == 0.25, cfg.view_reposition_fraction
    assert cfg.view_reposition_hold_seconds == 2.0, cfg.view_reposition_hold_seconds
    assert cfg.view_settle_seconds == 60.0, cfg.view_settle_seconds
    assert cfg.view_differs_area_fraction == 0.02, cfg.view_differs_area_fraction
    assert cfg.view_differs_hold_seconds == 120.0, cfg.view_differs_hold_seconds
    assert cfg.baseline_path == Path("./baseline.jpg"), cfg.baseline_path
    assert cfg.history_url is None, cfg.history_url
    assert cfg.history_ingest_token is None, cfg.history_ingest_token
    assert cfg.ptz_origin == "https://sprlive.pawshotel.au", cfg.ptz_origin
    assert cfg.ptz_cam_id == "sd24", cfg.ptz_cam_id
    assert cfg.ptz_username is None, cfg.ptz_username
    assert cfg.ptz_password is None, cfg.ptz_password
    assert cfg.vaapi_device is None, cfg.vaapi_device
    print(f"  defaults: {cfg}")


def check_config_parses_strings_to_types() -> None:
    env = {
        "WHEP_URL": "https://example.invalid/whep",
        "NTFY_TOPIC": "fake-topic-offline-only",
        "SNAPSHOT_DIR": "/tmp/shots",
        "MOTION_COOLDOWN_SECONDS": "2.5",
        "MOTION_AREA_FRACTION": "0.01",
        "VIEW_REPOSITION_FRACTION": "0.4",
        "VIEW_REPOSITION_HOLD_SECONDS": "3",
        "VIEW_SETTLE_SECONDS": "90",
        "VIEW_DIFFERS_AREA_FRACTION": "0.03",
        "VIEW_DIFFERS_HOLD_SECONDS": "45",
        "BASELINE_PATH": "/tmp/baseline.jpg",
        "HISTORY_URL": "https://cat-cam-history.example.workers.dev/",
        "HISTORY_INGEST_TOKEN": "test-ingest-token",
        "PTZ_ORIGIN": "https://sprlive.example.invalid/",
        "PTZ_CAM_ID": "sd99",
        "PTZ_USERNAME": "ptz-user",
        "PTZ_PASSWORD": "ptz-pass",
        "VAAPI_DEVICE": "/dev/dri/renderD128",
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
    assert isinstance(cfg.view_settle_seconds, float), type(cfg.view_settle_seconds)
    assert cfg.view_reposition_fraction == 0.4, cfg.view_reposition_fraction
    assert cfg.view_reposition_hold_seconds == 3.0, cfg.view_reposition_hold_seconds
    assert cfg.view_settle_seconds == 90.0, cfg.view_settle_seconds
    assert cfg.view_differs_area_fraction == 0.03, cfg.view_differs_area_fraction
    assert cfg.view_differs_hold_seconds == 45.0, cfg.view_differs_hold_seconds
    assert cfg.baseline_path == Path("/tmp/baseline.jpg"), cfg.baseline_path
    assert cfg.history_url == "https://cat-cam-history.example.workers.dev", cfg.history_url
    assert cfg.history_ingest_token == "test-ingest-token", cfg.history_ingest_token
    print(f"  parsed: cooldown={cfg.motion_cooldown_seconds!r} area={cfg.motion_area_fraction!r}")
    print(
        f"  parsed: reposition={cfg.view_reposition_fraction!r}"
        f" settle={cfg.view_settle_seconds!r}"
        f" differs={cfg.view_differs_area_fraction!r}"
    )
    print(f"  parsed: history_url={cfg.history_url!r}")
    assert cfg.ptz_origin == "https://sprlive.example.invalid", cfg.ptz_origin
    assert cfg.ptz_cam_id == "sd99", cfg.ptz_cam_id
    assert cfg.ptz_username == "ptz-user", cfg.ptz_username
    assert cfg.ptz_password == "ptz-pass", cfg.ptz_password
    assert "***" in repr(cfg) and "ptz-pass" not in repr(cfg), repr(cfg)
    print(f"  parsed: ptz_origin={cfg.ptz_origin!r} cam={cfg.ptz_cam_id!r} user={cfg.ptz_username!r}")
    assert cfg.vaapi_device == "/dev/dri/renderD128", cfg.vaapi_device
    print(f"  parsed: vaapi_device={cfg.vaapi_device!r}, and it is not checked here")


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


def synthetic_view_event(kind: str = "view_differs") -> viewmatch.ViewEvent:
    return viewmatch.ViewEvent(
        timestamp=datetime(2026, 8, 20, 14, 35, 7),
        frame=synthetic_frame(MOVED_RECT),
        kind=kind,
        area_fraction=0.031,
        held_seconds=180.0,
    )


def check_history_builds_the_right_request() -> None:
    event = synthetic_event()
    view_event = synthetic_view_event()
    origin = "https://cat-cam-history.example.workers.dev"
    token = "test-ingest-token"
    with mock.patch.object(notify.requests, "post") as post:
        post.return_value.json.return_value = {"key": "events/x.jpg", "evicted": 0}
        HistoryNotifier(origin, token).notify(event)
        HistoryNotifier(origin, token).notify(view_event)

    assert post.call_count == 2, post.call_count
    motion_call, view_call = post.call_args_list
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
    assert view_call.kwargs["headers"]["X-Alert-Kind"] == "view_differs"

    decoded = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == event.frame.shape, (decoded.shape, event.frame.shape)
    print(f"  POST {motion_call.args[0]}")
    print(f"  motion kind={headers['X-Alert-Kind']} ts={headers['X-Alert-Timestamp']}")
    print(f"  view kind={view_call.kwargs['headers']['X-Alert-Kind']}")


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
        view_reposition_fraction=0.25,
        view_reposition_hold_seconds=2.0,
        view_settle_seconds=60.0,
        view_differs_area_fraction=0.02,
        view_differs_hold_seconds=120.0,
        baseline_path=Path("/tmp/baseline-does-not-exist.jpg"),
        history_url=history_url,
        history_ingest_token=history_ingest_token,
        ptz_origin="https://sprlive.pawshotel.au",
        ptz_cam_id="sd24",
        ptz_username=None,
        ptz_password=None,
        vaapi_device=None,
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
            timestamp=datetime(2026, 8, 21, 14, 30, 5 + offset),
            frame=synthetic_frame(RECT),
            kind=kind,
            area_fraction=0.031,
            held_seconds=180.0,
        )
        for offset, kind in enumerate(
            ("view_rebaselined", "view_differs", "view_matches")
        )
    ]
    alerts: list[Alert] = list(events)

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

    assert len(written) == 3, written
    assert [c.kwargs["headers"]["X-Alert-Kind"] for c in post.call_args_list] == [
        "view_rebaselined", "view_differs", "view_matches",
    ]
    headers = [call.kwargs["headers"] for call in put.call_args_list]
    assert [h["Title"] for h in headers] == [
        "Camera view reset", "View no longer matches", "View matches again",
    ], headers
    assert [h["Message"] for h in headers] == [a.describe() for a in alerts]
    assert headers[0]["Message"] == (
        "camera view reset, new baseline captured after 3m 00s settling"
    ), headers[0]
    # The wording is the feature here. This signal cannot tell a cat that left
    # from a cat that moved, so any of these words would be a claim it cannot
    # back, and a future reader would inherit the overclaim from the alert text.
    prose = " ".join(h["Title"] + " " + h["Message"] for h in headers).lower()
    for overclaim in ("cat", "missing", "present", "absent", "empty", "pepper"):
        assert overclaim not in prose, (overclaim, prose)
    for call in put.call_args_list:
        assert call.kwargs["data"].startswith(JPEG_MAGIC)

    for header in headers:
        print(f"  {header['Title']}: {header['Message']}")
    print(f"  one notifier stack drove all three, snapshots: {written}")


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

    async def fake_session(cfg, detector, view, notifiers) -> None:
        sessions.append((id(detector), id(view)))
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
    print("  same MotionDetector and ViewWatcher objects every time, so the")
    print("  differs debounce counts through the outage instead of restarting")


def check_the_watch_loop_stops_detecting_motion_while_the_camera_is_moving() -> None:
    """The whole loop, without a camera: reposition, settle, rebaseline, alert.

    A camera being repointed makes most of the frame differ from the last one,
    which is exactly what MotionDetector is built to shout about. Every frame of
    a reposition would otherwise arrive as a "Cat motion" alert, so the watch
    loop has to stop asking it while the view watcher says the picture is moving.
    """
    scene = enclosure_frame()
    moved = _repositioned(scene, 600)
    script = [scene] * 30 + [moved] * 400 + [scene] * 10
    seen_by_motion: list[int] = []
    resets = 0
    served = 0

    class ScriptedTrack:
        async def recv(self) -> SimpleNamespace:
            nonlocal served
            if served >= len(script):
                raise whep.MediaStreamError("Connection closed")
            frame = script[served]
            served += 1
            return SimpleNamespace(to_ndarray=lambda format, f=frame: f)

    class RecordingDetector:
        def process(self, frame: np.ndarray) -> None:
            seen_by_motion.append(served)
            return None

        def reset(self) -> None:
            nonlocal resets
            resets += 1

    stream = WhepStream("https://example.invalid/whep")
    stream._track = ScriptedTrack()
    clock = FakeClock()
    dispatched: list[str] = []

    async def recording_dispatch(notifiers, alert) -> None:
        dispatched.append(alert.kind)

    with tempfile.TemporaryDirectory() as tmp:
        watcher = _watcher(Path(tmp), clock)

        original = watcher.process

        def ticking(frame):
            clock.advance(0.5)
            return original(frame)

        watcher.process = ticking

        async def drive() -> None:
            with mock.patch.object(WhepStream, "connect", lambda self: asyncio.sleep(0)), \
                 mock.patch.object(WhepStream, "close", lambda self: asyncio.sleep(0)), \
                 mock.patch.object(watch_module, "dispatch", recording_dispatch), \
                 mock.patch.object(watch_module, "WhepStream", lambda url: stream):
                await watch_module.stream_session(
                    config_with(None), RecordingDetector(), watcher, []
                )

        asyncio.run(drive())
        persisted = cv2.imread(str(Path(tmp) / "baseline.jpg"))

    assert dispatched == ["view_rebaselined", "view_rebaselined"], dispatched
    assert resets == 2, f"the motion reference was not reset on rebaseline: {resets}"
    assert persisted is not None, "no baseline survived the session"
    skipped = served - len(seen_by_motion)
    assert skipped > 100, f"only {skipped} frames were withheld from motion detection"

    print(f"  {served} frames served, {len(seen_by_motion)} reached motion detection")
    print(f"  {skipped} withheld while the view watcher was REPOSITIONING")
    print(f"  dispatched {dispatched}, motion reference reset {resets}x")


def h264_bitstream(image: np.ndarray) -> bytes:
    """`image` as one annex-b h264 keyframe, shaped the way a WHEP frame arrives.

    zerolatency and no B-frames are what make the decoder hand the frame back on
    the first call instead of holding it for reordering.
    """
    encoder = av.CodecContext.create("libx264", "w")
    encoder.width, encoder.height = image.shape[1], image.shape[0]
    encoder.pix_fmt = "yuv420p"
    encoder.options = {"tune": "zerolatency"}
    encoder.max_b_frames = 0
    frame = av.VideoFrame.from_ndarray(image, format="bgr24")
    packets = encoder.encode(frame) + encoder.encode(None)
    return b"".join(bytes(packet) for packet in packets)


def decode_one(decoder: H264Decoder, bitstream: bytes) -> np.ndarray:
    frames = decoder.decode(JitterFrame(data=bitstream, timestamp=0))
    assert len(frames) == 1, f"decoded {len(frames)} frames, wanted 1"
    return frames[0].to_ndarray(format="bgr24")


def current_decoder_init() -> Any:
    """H264Decoder's live __init__, so a test can see hwdecode replace it."""
    return vars(H264Decoder)["__init__"]


def check_hardware_decode_stays_off_unless_a_device_is_named() -> None:
    """The default path on every box but the one Linux server. It must be inert.

    `enable_vaapi_decode` replaces a class attribute on one of aiortc's decoders
    for the life of the process, so "off" has to mean genuinely never called,
    not called and declined.
    """
    before = current_decoder_init()
    calls: list[str] = []

    async def stop_after_one(cfg, detector, view, notifiers) -> None:
        raise KeyboardInterrupt

    with mock.patch.object(
        watch_module, "enable_vaapi_decode", lambda d: calls.append(d)
    ), mock.patch.object(watch_module, "stream_session", stop_after_one):
        try:
            asyncio.run(watch_module.watch(config_with(None)))
        except KeyboardInterrupt:
            pass

    assert calls == [], f"hardware decode was set up without being asked: {calls}"
    assert current_decoder_init() is before, "aiortc's decoder was replaced anyway"

    decoder = H264Decoder()
    assert not decoder.codec.is_hwaccel, "decoder came up on hardware"
    source = synthetic_frame(RECT)
    decoded = decode_one(decoder, h264_bitstream(source))
    assert decoded.shape == source.shape, (decoded.shape, source.shape)
    print("  VAAPI_DEVICE unset: enable_vaapi_decode never called,")
    print(f"  aiortc's H264Decoder untouched, software {decoder.codec.name} decoded")
    print(f"  a {decoded.shape} {decoded.dtype} frame")


def check_hardware_decode_falls_back_instead_of_crashing() -> None:
    """Every way VAAPI can be unavailable, on any box, ends in software decode.

    Which branch a given machine takes depends on how its `av` was built, so
    this asserts on the outcome and prints the reason rather than pinning the
    reason. A Mac takes the "built without VAAPI" branch for every case.
    """
    before = current_decoder_init()
    with tempfile.TemporaryDirectory() as tmp:
        not_a_device = Path(tmp) / "renderD128"
        not_a_device.write_bytes(b"")
        unopenable = Path(tmp) / "renderD129"
        unopenable.write_bytes(b"")
        unopenable.chmod(0o000)
        cases = {
            "missing device": "/dev/dri/renderD_nope",
            "not a render node": str(not_a_device),
            "cannot be opened": str(unopenable),
            "a directory": tmp,
        }
        for name, device in cases.items():
            with mock.patch.object(hwdecode.log, "warning") as warned:
                assert hwdecode.enable_vaapi_decode(device) is False, name
            assert warned.call_count == 1, f"{name}: {warned.call_count} warnings"
            message = warned.call_args.args[0] % warned.call_args.args[1:]
            assert "software decode" in message, message
            assert device in message, message
            print(f"  {name}: {message}")

    assert current_decoder_init() is before, "a rejected device replaced the decoder"
    decoder = H264Decoder()
    assert not decoder.codec.is_hwaccel, "decoder came up on hardware"
    source = synthetic_frame(RECT)
    decoded = decode_one(decoder, h264_bitstream(source))
    assert decoded.shape == source.shape, (decoded.shape, source.shape)
    print(f"  after all of them, software decode still returns a {decoded.shape} frame")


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
    check_ntfy_builds_the_right_request,
    check_history_builds_the_right_request,
    check_snapshot_writes_a_readable_jpg,
    check_ntfy_absent_without_a_topic,
    check_history_absent_without_url,
    check_dispatch_survives_a_failing_notifier,
    check_ptz_login_then_move,
    check_ptz_rejects_bad_direction_and_failed_login,
    check_total_changed_area_survives_a_fragmented_difference,
    check_first_run_adopts_what_is_in_frame_and_persists_it,
    check_a_cat_sized_change_is_never_read_as_the_camera_moving,
    check_a_reposition_waits_out_the_settle_timer_then_rebaselines,
    check_view_event_satisfies_the_alert_protocol,
    check_frames_ends_cleanly_when_the_track_drops,
    check_watch_reconnects_and_keeps_the_same_detectors,
    check_the_watch_loop_stops_detecting_motion_while_the_camera_is_moving,
    check_hardware_decode_stays_off_unless_a_device_is_named,
    check_hardware_decode_falls_back_instead_of_crashing,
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
