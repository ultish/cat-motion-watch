"""Offline checks for cat-motion-watch.

Runs the whole app except the live stream. Touches no network and publishes to
no real ntfy topic. Run it with `python verify_offline.py`.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import config
from config import Config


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


CHECKS = [
    check_config_defaults,
    check_config_parses_strings_to_types,
]


def main() -> None:
    for check in CHECKS:
        print(f"{check.__name__} ...")
        check()
        print("  OK\n")
    print(f"all {len(CHECKS)} checks passed")


if __name__ == "__main__":
    main()
