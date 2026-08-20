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
    presence_check_interval_seconds: float
    presence_confidence_threshold: float

    @classmethod
    def from_env(cls) -> Config:
        load_dotenv()
        topic = os.getenv("NTFY_TOPIC", "").strip()
        return cls(
            whep_url=os.getenv("WHEP_URL", "https://spr.pawshotel.au/sd24/whep"),
            ntfy_topic=topic or None,
            snapshot_dir=Path(os.getenv("SNAPSHOT_DIR", "./snapshots")),
            motion_cooldown_seconds=float(os.getenv("MOTION_COOLDOWN_SECONDS", "20")),
            motion_area_fraction=float(os.getenv("MOTION_AREA_FRACTION", "0.005")),
            presence_absent_timeout_seconds=float(
                os.getenv("PRESENCE_ABSENT_TIMEOUT_SECONDS", "300")
            ),
            presence_check_interval_seconds=float(
                os.getenv("PRESENCE_CHECK_INTERVAL_SECONDS", "3")
            ),
            presence_confidence_threshold=float(
                os.getenv("PRESENCE_CONFIDENCE_THRESHOLD", "0.25")
            ),
        )
