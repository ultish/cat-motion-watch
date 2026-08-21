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
    view_reposition_fraction: float
    view_reposition_hold_seconds: float
    view_settle_seconds: float
    view_differs_area_fraction: float
    view_differs_hold_seconds: float
    baseline_path: Path
    history_url: str | None
    history_ingest_token: str | None
    ptz_origin: str
    ptz_cam_id: str
    ptz_username: str | None
    ptz_password: str | None
    vaapi_device: str | None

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
        differs_area = float(os.getenv("VIEW_DIFFERS_AREA_FRACTION", "0.02"))
        reposition_fraction = float(os.getenv("VIEW_REPOSITION_FRACTION", "0.25"))
        # The two populations this has to sit between were measured on this
        # camera on 2026-08-21: real cat-sized movement reaches 8% of frame, and
        # the smallest real one-tap reposition covers 38.6%. Anything at or below
        # 0.10 is inside the cat's range, so it would rebaseline every time she
        # crossed the frame and quietly destroy the signal it exists to produce.
        if reposition_fraction <= 0.10:
            raise ValueError(
                "VIEW_REPOSITION_FRACTION must be above 0.10; real cat movement on "
                f"this camera reaches 0.08 of frame (got {reposition_fraction})"
            )
        if reposition_fraction <= differs_area:
            raise ValueError(
                "VIEW_REPOSITION_FRACTION must be above VIEW_DIFFERS_AREA_FRACTION, "
                f"got {reposition_fraction} and {differs_area}"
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
            view_reposition_fraction=reposition_fraction,
            view_reposition_hold_seconds=float(
                os.getenv("VIEW_REPOSITION_HOLD_SECONDS", "2")
            ),
            view_settle_seconds=float(os.getenv("VIEW_SETTLE_SECONDS", "60")),
            view_differs_area_fraction=differs_area,
            view_differs_hold_seconds=float(
                os.getenv("VIEW_DIFFERS_HOLD_SECONDS", "120")
            ),
            baseline_path=Path(os.getenv("BASELINE_PATH", "./baseline.jpg")),
            history_url=history_url,
            history_ingest_token=history_ingest_token,
            ptz_origin=ptz_origin,
            ptz_cam_id=os.getenv("PTZ_CAM_ID", "sd24").strip() or "sd24",
            ptz_username=ptz_username,
            ptz_password=ptz_password,
            # Deliberately not checked here. A device that has gone missing must
            # not stop the watcher from starting; hwdecode.py reports it and
            # falls back to software decode instead.
            vaapi_device=os.getenv("VAAPI_DEVICE", "").strip() or None,
        )
