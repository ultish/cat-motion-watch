from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Protocol

import cv2
import requests

from motion import MotionEvent

log = logging.getLogger(__name__)

# argv keeps the message out of the AppleScript source, so text from a frame
# label or a future classifier can never be evaluated as code.
_OSASCRIPT = """on run argv
display notification (item 1 of argv) with title (item 2 of argv)
end run"""


class Notifier(Protocol):
    def notify(self, event: MotionEvent) -> None: ...


def _summary(event: MotionEvent) -> str:
    x, y, w, h = event.bbox
    return f"{event.area_fraction:.1%} of frame moved at ({x},{y}) {w}x{h}"


class TerminalNotifier:
    def notify(self, event: MotionEvent) -> None:
        print(f"[{event.timestamp:%Y-%m-%d %H:%M:%S}] motion: {_summary(event)}")


class MacNotifier:
    def __init__(self, title: str = "Cat motion") -> None:
        self._title = title

    def notify(self, event: MotionEvent) -> None:
        subprocess.run(
            ["osascript", "-e", _OSASCRIPT, _summary(event), self._title],
            check=True,
            capture_output=True,
            timeout=10,
        )


class SnapshotNotifier:
    def __init__(self, snapshot_dir: Path) -> None:
        self._snapshot_dir = snapshot_dir

    def notify(self, event: MotionEvent) -> None:
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        path = self._snapshot_dir / f"{event.timestamp:%Y%m%d-%H%M%S-%f}.jpg"
        if not cv2.imwrite(str(path), event.frame):
            raise OSError(f"cv2.imwrite failed for {path}")
        log.info("snapshot written: %s", path)


class NtfyNotifier:
    def __init__(self, topic: str, title: str = "Cat motion") -> None:
        self._url = f"https://ntfy.sh/{topic}"
        self._title = title

    def notify(self, event: MotionEvent) -> None:
        encoded, buffer = cv2.imencode(".jpg", event.frame)
        if not encoded:
            raise OSError("cv2.imencode failed for the motion frame")

        response = requests.put(
            self._url,
            data=buffer.tobytes(),
            headers={
                "Content-Type": "image/jpeg",
                "Filename": f"{event.timestamp:%Y%m%d-%H%M%S}.jpg",
                "Title": self._title,
                "Message": _summary(event),
                "Tags": "cat",
            },
            timeout=15,
        )
        response.raise_for_status()
        log.info("ntfy alert published to %s", self._url)
