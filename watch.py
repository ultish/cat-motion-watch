from __future__ import annotations

import argparse
import asyncio
import logging
import time

from config import Config
from hwdecode import enable_vaapi_decode
from motion import MotionDetector
from notify import (
    Alert,
    HistoryNotifier,
    Notifier,
    NtfyNotifier,
    SnapshotNotifier,
    TerminalNotifier,
)
from viewmatch import ViewWatcher
from whep import WhepStream

log = logging.getLogger("watch")

HEARTBEAT_SECONDS = 5.0
RECONNECT_DELAY_SECONDS = 5.0


def build_notifiers(config: Config) -> list[Notifier]:
    notifiers: list[Notifier] = [
        TerminalNotifier(),
        SnapshotNotifier(config.snapshot_dir),
    ]
    if config.ntfy_topic:
        notifiers.append(NtfyNotifier(config.ntfy_topic))
    if config.history_url and config.history_ingest_token:
        notifiers.append(
            HistoryNotifier(config.history_url, config.history_ingest_token)
        )
    return notifiers


def build_view_watcher(config: Config) -> ViewWatcher:
    watcher = ViewWatcher(
        baseline_path=config.baseline_path,
        reposition_fraction=config.view_reposition_fraction,
        reposition_hold_seconds=config.view_reposition_hold_seconds,
        settle_seconds=config.view_settle_seconds,
        differs_area_fraction=config.view_differs_area_fraction,
        differs_hold_seconds=config.view_differs_hold_seconds,
    )
    if not watcher.has_baseline:
        log.info(
            "no baseline at %s, so the first frame of this run becomes one",
            config.baseline_path,
        )
    return watcher


async def dispatch(notifiers: list[Notifier], alert: Alert) -> None:
    results = await asyncio.gather(
        *(asyncio.to_thread(notifier.notify, alert) for notifier in notifiers),
        return_exceptions=True,
    )
    for notifier, result in zip(notifiers, results):
        if isinstance(result, BaseException):
            log.error("%s failed: %r", type(notifier).__name__, result)


async def watch(config: Config) -> None:
    # This replaces aiortc's decoder class, so it has to happen before any WHEP
    # session builds one, and it only ever has to happen once.
    if config.vaapi_device:
        enable_vaapi_decode(config.vaapi_device)

    detector = MotionDetector(
        min_area_fraction=config.motion_area_fraction,
        cooldown_seconds=config.motion_cooldown_seconds,
    )
    view = build_view_watcher(config)
    notifiers = build_notifiers(config)
    log.info("notifiers: %s", ", ".join(type(n).__name__ for n in notifiers))

    # The detectors are built once, above the reconnect loop, and outlive any
    # single WHEP session. Rebuilding them per session would restart the differs
    # debounce, so a dropped connection would silently postpone an alert by
    # another full hold instead of counting through the outage.
    while True:
        try:
            await stream_session(config, detector, view, notifiers)
        except Exception:
            log.exception("stream session failed")
        log.info("reconnecting in %.0fs", RECONNECT_DELAY_SECONDS)
        await asyncio.sleep(RECONNECT_DELAY_SECONDS)


async def stream_session(
    config: Config,
    detector: MotionDetector,
    view: ViewWatcher,
    notifiers: list[Notifier],
) -> None:
    async with WhepStream(config.whep_url) as stream:
        frames = 0
        started = last_heartbeat = time.monotonic()
        async for frame in stream.frames():
            frames += 1

            # The view watcher runs first, because its answer decides whether
            # this frame is worth showing the motion detector at all.
            view_event = view.process(frame)
            if view_event is not None:
                log.info("view: %s", view_event.describe())
                if view_event.kind == "view_rebaselined":
                    # The picture has just moved somewhere new. The running
                    # average the detector built describes a view the camera has
                    # left, so without this the first frames at the new position
                    # would read as the camera's own travel.
                    detector.reset()
                await dispatch(notifiers, view_event)

            # While the camera is being repointed, every frame differs from the
            # last over most of its area. That is the picture moving on purpose
            # and there is nothing in it worth detecting.
            if not view.repositioning:
                event = detector.process(frame)
                if event is not None:
                    log.info(
                        "motion: area=%.5f bbox=%s", event.area_fraction, event.bbox
                    )
                    await dispatch(notifiers, event)

            now = time.monotonic()
            if now - last_heartbeat >= HEARTBEAT_SECONDS:
                log.debug("%d frames, %.1f fps", frames, frames / (now - started))
                last_heartbeat = now

    elapsed = time.monotonic() - started
    log.info("session ended after %d frames over %.0fs", frames, elapsed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Watch a WHEP pet-cam stream and alert on motion."
    )
    parser.add_argument("--debug", action="store_true", help="log at DEBUG level")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    # aiortc logs every SDP line and every RTP packet at DEBUG, which buries the
    # heartbeat that --debug exists to show.
    for noisy in ("aiortc", "aioice", "av", "urllib3", "charset_normalizer", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.INFO)

    try:
        asyncio.run(watch(Config.from_env()))
    except (KeyboardInterrupt, asyncio.CancelledError):
        log.info("interrupted, WHEP session torn down, exiting")


if __name__ == "__main__":
    main()
