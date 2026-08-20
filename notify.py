from __future__ import annotations

import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import requests

log = logging.getLogger(__name__)

# argv keeps the message out of the AppleScript source, so text from a frame
# label or a future classifier can never be evaluated as code.
_OSASCRIPT = """on run argv
display notification (item 1 of argv) with title (item 2 of argv)
end run"""


class Alert(Protocol):
    timestamp: datetime
    frame: np.ndarray
    title: str
    kind: str

    def describe(self) -> str: ...


class Notifier(Protocol):
    def notify(self, alert: Alert) -> None: ...


class TerminalNotifier:
    def notify(self, alert: Alert) -> None:
        print(f"[{alert.timestamp:%Y-%m-%d %H:%M:%S}] {alert.title}: {alert.describe()}")


# Kept, but deliberately absent from watch.build_notifiers(). Put `MacNotifier()`
# back in that list to restore the macOS banners.
class MacNotifier:
    def notify(self, alert: Alert) -> None:
        subprocess.run(
            ["osascript", "-e", _OSASCRIPT, alert.describe(), alert.title],
            check=True,
            capture_output=True,
            timeout=10,
        )


class SnapshotNotifier:
    def __init__(self, snapshot_dir: Path) -> None:
        self._snapshot_dir = snapshot_dir

    def notify(self, alert: Alert) -> None:
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = self._snapshot_dir / f"{alert.timestamp:%Y%m%d-%H%M%S-%f}.jpg"
        if not cv2.imwrite(str(path), alert.frame):
            raise OSError(f"cv2.imwrite failed for {path}")
        log.info("snapshot written: %s", path)


class NtfyNotifier:
    def __init__(self, topic: str) -> None:
        self._url = f"https://ntfy.sh/{topic}"

    def notify(self, alert: Alert) -> None:
        encoded, buffer = cv2.imencode(".jpg", alert.frame)
        if not encoded:
            raise OSError("cv2.imencode failed for the alert frame")

        response = requests.put(
            self._url,
            data=buffer.tobytes(),
            headers={
                "Content-Type": "image/jpeg",
                "Filename": f"{alert.timestamp:%Y%m%d-%H%M%S}.jpg",
                "Title": alert.title,
                "Message": alert.describe(),
                "Tags": "cat",
            },
            timeout=15,
        )
        response.raise_for_status()
        log.info("ntfy alert published to %s", self._url)


class HistoryNotifier:
    def __init__(self, url: str, token: str) -> None:
        self._ingest_url = url.rstrip("/") + "/ingest"
        self._token = token

    def notify(self, alert: Alert) -> None:
        encoded, buffer = cv2.imencode(".jpg", alert.frame)
        if not encoded:
            raise OSError("cv2.imencode failed for the alert frame")

        response = requests.post(
            self._ingest_url,
            data=buffer.tobytes(),
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "image/jpeg",
                "X-Alert-Kind": alert.kind,
                "X-Alert-Timestamp": alert.timestamp.astimezone().isoformat(),
                "X-Alert-Message": alert.describe(),
            },
            timeout=15,
        )
        response.raise_for_status()
        try:
            key = response.json().get("key")
        except ValueError:
            key = None
        log.info("history ingest %s -> %s", response.status_code, key)
