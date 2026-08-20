from __future__ import annotations

import argparse
import asyncio
import logging
import time

from config import Config
from motion import MotionDetector
from notify import (
    Alert,
    HistoryNotifier,
    Notifier,
    NtfyNotifier,
    SnapshotNotifier,
    TerminalNotifier,
)
from presence import PresenceDetector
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


async def dispatch(notifiers: list[Notifier], alert: Alert) -> None:
    results = await asyncio.gather(
        *(asyncio.to_thread(notifier.notify, alert) for notifier in notifiers),
        return_exceptions=True,
    )
    for notifier, result in zip(notifiers, results):
        if isinstance(result, BaseException):
            log.error("%s failed: %r", type(notifier).__name__, result)


async def watch(config: Config) -> None:
    detector = MotionDetector(
        min_area_fraction=config.motion_area_fraction,
        cooldown_seconds=config.motion_cooldown_seconds,
    )
    presence = PresenceDetector(
        absent_timeout_seconds=config.presence_absent_timeout_seconds,
        check_interval_seconds=config.presence_check_interval_seconds,
        confidence_threshold=config.presence_confidence_threshold,
    )
    notifiers = build_notifiers(config)
    log.info("notifiers: %s", ", ".join(type(n).__name__ for n in notifiers))

    # The detectors are built once, above the reconnect loop, and outlive any
    # single WHEP session. Rebuilding them per session would reset the presence
    # clock, so a dropped connection would silently postpone a cat_missing
    # alert by another full timeout instead of counting through the outage.
    while True:
        try:
            await stream_session(config, detector, presence, notifiers)
        except Exception:
            log.exception("stream session failed")
        log.info("reconnecting in %.0fs", RECONNECT_DELAY_SECONDS)
        await asyncio.sleep(RECONNECT_DELAY_SECONDS)


async def stream_session(
    config: Config,
    detector: MotionDetector,
    presence: PresenceDetector,
    notifiers: list[Notifier],
) -> None:
    async with WhepStream(config.whep_url) as stream:
        frames = 0
        started = last_heartbeat = time.monotonic()
        async for frame in stream.frames():
            frames += 1
            event = detector.process(frame)
            if event is not None:
                log.info(
                    "motion: area=%.5f bbox=%s", event.area_fraction, event.bbox
                )
                await dispatch(notifiers, event)

            presence_event = presence.process(frame)
            if presence_event is not None:
                log.info(
                    "presence: %s after %.1fs",
                    presence_event.kind,
                    presence_event.absent_seconds,
                )
                await dispatch(notifiers, presence_event)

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
