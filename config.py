from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    whep_url: str
    ntfy_topic: str | None
    snapshot_dir: Path
    motion_cooldown_seconds: float
    motion_area_fraction: float
    presence_absent_timeout_seconds: float
    presence_sweep_interval_seconds: float
    presence_occupancy_area_fraction: float
    presence_occupancy_min_solidity: float
    baseline_dir: Path
    history_url: str | None
    history_ingest_token: str | None
    ptz_origin: str
    ptz_cam_id: str
    ptz_username: str | None
    ptz_password: str | None

    def __repr__(self) -> str:
        fields = []
        for name, value in self.__dict__.items():
            if name == "ptz_password" and value is not None:
                value = "***"
            fields.append(f"{name}={value!r}")
        return f"Config({', '.join(fields)})"

    @classmethod
    def from_env(cls) -> Config:
        load_dotenv()
        topic = os.getenv("NTFY_TOPIC", "").strip()
        history_url = os.getenv("HISTORY_URL", "").strip() or None
        history_ingest_token = os.getenv("HISTORY_INGEST_TOKEN", "").strip() or None
        if (history_url is None) != (history_ingest_token is None):
            raise ValueError(
                "HISTORY_URL and HISTORY_INGEST_TOKEN must be set together"
            )
        if history_url is not None:
            history_url = history_url.rstrip("/")
            if not history_url.startswith(("https://", "http://")):
                raise ValueError("HISTORY_URL must be an http(s) origin")
        ptz_origin = os.getenv("PTZ_ORIGIN", "https://sprlive.pawshotel.au").strip().rstrip(
            "/"
        )
        if not ptz_origin.startswith(("https://", "http://")):
            raise ValueError("PTZ_ORIGIN must be an http(s) origin")
        # One sweep moves the head ten times and takes about 25 seconds of real
        # time. An interval near that would leave the camera slewing more or less
        # constantly, which is both hard on the mechanism and useless: motion
        # detection is skipped for every frame a sweep consumes.
        sweep_interval = float(os.getenv("PRESENCE_SWEEP_INTERVAL_SECONDS", "300"))
        if sweep_interval < 60:
            raise ValueError(
                "PRESENCE_SWEEP_INTERVAL_SECONDS must be at least 60; one sweep "
                f"alone takes about 25s of camera movement (got {sweep_interval})"
            )
        ptz_username = os.getenv("PTZ_USERNAME", "").strip() or None
        ptz_password = os.getenv("PTZ_PASSWORD", "").strip() or None
        if (ptz_username is None) != (ptz_password is None):
            raise ValueError("PTZ_USERNAME and PTZ_PASSWORD must be set together")
        return cls(
            whep_url=os.getenv("WHEP_URL", "https://spr.pawshotel.au/sd24/whep"),
            ntfy_topic=topic or None,
            snapshot_dir=Path(os.getenv("SNAPSHOT_DIR", "./snapshots")),
            motion_cooldown_seconds=float(os.getenv("MOTION_COOLDOWN_SECONDS", "20")),
            motion_area_fraction=float(os.getenv("MOTION_AREA_FRACTION", "0.005")),
            presence_absent_timeout_seconds=float(
                os.getenv("PRESENCE_ABSENT_TIMEOUT_SECONDS", "900")
            ),
            presence_sweep_interval_seconds=sweep_interval,
            presence_occupancy_area_fraction=float(
                os.getenv("PRESENCE_OCCUPANCY_AREA_FRACTION", "0.005")
            ),
            presence_occupancy_min_solidity=float(
                os.getenv("PRESENCE_OCCUPANCY_MIN_SOLIDITY", "0.85")
            ),
            baseline_dir=Path(os.getenv("BASELINE_DIR", "./baselines")),
            history_url=history_url,
            history_ingest_token=history_ingest_token,
            ptz_origin=ptz_origin,
            ptz_cam_id=os.getenv("PTZ_CAM_ID", "sd24").strip() or "sd24",
            ptz_username=ptz_username,
            ptz_password=ptz_password,
        )
