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
        )
