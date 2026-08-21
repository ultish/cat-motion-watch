from __future__ import annotations

import argparse
import asyncio
import logging
import time

from config import Config
from motion import MotionDetector
from occupancy import OccupancySweeper, load_baselines
from notify import (
    Alert,
    HistoryNotifier,
    Notifier,
    NtfyNotifier,
    SnapshotNotifier,
    TerminalNotifier,
)
from presence import PresenceDetector
from ptz import PtzClient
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


def build_sweeper(config: Config) -> OccupancySweeper | None:
    """The sweeper, or None with one line saying why presence is switched off.

    Built once per process, above the reconnect loop, so the warning appears at
    startup and not once per sweep interval forever.
    """
    if config.ptz_username is None or config.ptz_password is None:
        log.warning(
            "PTZ_USERNAME/PTZ_PASSWORD unset, so the camera cannot sweep: "
            "presence detection is disabled, motion detection is unaffected"
        )
        return None

    baselines = load_baselines(config.baseline_dir)
    if not baselines.complete:
        # Guessing here would be worse than doing nothing. Without a photo of the
        # empty enclosure there is no way to tell an empty enclosure from a full
        # one, and a wrong guess either cries wolf or hides a real absence.
        log.warning(
            "no empty-enclosure baseline for %s in %s: presence detection is "
            "disabled until you run `python capture_baselines.py` at a moment "
            "the enclosure is confirmed empty. Motion detection is unaffected",
            ", ".join(baselines.missing),
            config.baseline_dir,
        )
        return None

    log.info("presence sweeps every %.0fs against baselines in %s",
             config.presence_sweep_interval_seconds, config.baseline_dir)
    return OccupancySweeper(
        ptz=PtzClient.from_config(config),
        baselines=baselines,
        min_area_fraction=config.presence_occupancy_area_fraction,
        min_solidity=config.presence_occupancy_min_solidity,
    )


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
    )
    sweeper = build_sweeper(config)
    notifiers = build_notifiers(config)
    log.info("notifiers: %s", ", ".join(type(n).__name__ for n in notifiers))

    # The detectors are built once, above the reconnect loop, and outlive any
    # single WHEP session. Rebuilding them per session would reset the presence
    # clock, so a dropped connection would silently postpone a cat_missing
    # alert by another full timeout instead of counting through the outage.
    while True:
        try:
            await stream_session(config, detector, presence, sweeper, notifiers)
        except Exception:
            log.exception("stream session failed")
        log.info("reconnecting in %.0fs", RECONNECT_DELAY_SECONDS)
        await asyncio.sleep(RECONNECT_DELAY_SECONDS)


async def stream_session(
    config: Config,
    detector: MotionDetector,
    presence: PresenceDetector,
    sweeper: OccupancySweeper | None,
    notifiers: list[Notifier],
) -> None:
    async with WhepStream(config.whep_url) as stream:
        frames = 0
        started = last_heartbeat = time.monotonic()
        next_sweep = started + config.presence_sweep_interval_seconds
        # Held as an object rather than iterated anonymously so a sweep can pull
        # its own frames from the same live connection. Opening a second WHEP
        # session for the sweep would mean two subscribers to one camera.
        frame_iter = stream.frames()
        async for frame in frame_iter:
            frames += 1
            event = detector.process(frame)
            if event is not None:
                log.info(
                    "motion: area=%.5f bbox=%s", event.area_fraction, event.bbox
                )
                await dispatch(notifiers, event)

            now = time.monotonic()
            if sweeper is not None and now >= next_sweep:
                # The sweep pulls its frames through anext() rather than through
                # this loop body, so motion detection never sees them. That is
                # correct: the picture is being slewed on purpose, and every one
                # of those frames would otherwise read as a whole-frame movement.
                result = await sweeper.sweep(lambda: anext(frame_iter))
                log.info("sweep: %s -> found at %s", result.describe(),
                         result.occupied_positions or "nowhere")
                if result.all_occupied:
                    log.warning(
                        "every position differs from its baseline, which one cat "
                        "cannot cause: the framing has probably drifted off the "
                        "baselines. Recapture with `python capture_baselines.py` "
                        "next time the enclosure is empty"
                    )

                # The camera has just travelled and come back. The reference the
                # detector built before the sweep describes a view it is no
                # longer pointing at, so the first frame home would diff against
                # a stale scene and report the camera's own travel as motion.
                detector.reset()
                next_sweep = time.monotonic() + config.presence_sweep_interval_seconds

                presence_event = presence.record_sweep(result)
                if presence_event is not None:
                    log.info(
                        "presence: %s after %.1fs",
                        presence_event.kind,
                        presence_event.absent_seconds,
                    )
                    await dispatch(notifiers, presence_event)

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
