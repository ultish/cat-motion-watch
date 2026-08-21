from __future__ import annotations

import argparse
import logging
import re
from typing import Any

import requests

from config import Config

log = logging.getLogger("ptz")

DIRECTIONS = ("up", "down", "left", "right", "home")
_NONCE_RE = re.compile(r'var PTZ_NONCE = "([^"]+)"')

# Tap offsets from the home framing as (pan, tilt): pan counts right, tilt
# counts up. Calibrated by hand against real frames, and these six are the whole
# safe range. `down2` is the mechanical floor, confirmed by a third down tap
# returning a frame identical to the second. Do not add a seventh entry without
# moving the real camera and looking at what comes back, because a tap into a
# stop is silent: the API still answers {"ok": true} and nothing moves.
POSITIONS: dict[str, tuple[int, int]] = {
    "home": (0, 0),
    "up1": (0, 1),
    "down1": (0, -1),
    "down2": (0, -2),
    "left1": (-1, 0),
    "right1": (1, 0),
}

# Visiting order for a full sweep, arranged so consecutive positions are near
# each other: this tour costs 9 taps plus 1 more to get home, against 16 for the
# worst ordering of the same six.
SWEEP_ORDER = ("home", "up1", "down1", "down2", "left1", "right1")

_STEPS = {"right": (1, 0), "left": (-1, 0), "up": (0, 1), "down": (0, -1)}


class PtzError(RuntimeError):
    pass


class PtzClient:
    def __init__(
        self,
        origin: str,
        cam_id: str,
        username: str,
        password: str,
        session: requests.Session | None = None,
    ) -> None:
        self._origin = origin.rstrip("/")
        self._cam_id = cam_id
        self._username = username
        self._password = password
        self._session = session or requests.Session()
        self._session.headers.setdefault("User-Agent", "cat-motion-watch/ptz")
        self._nonce: str | None = None
        # The camera reports no position and the home command does not work, so
        # where the head is pointing is only ever what this counter says it is.
        # It starts at home, which assumes the camera was left at home. A manual
        # `python ptz.py up` between runs invalidates that; undo it by hand.
        self._offset = POSITIONS["home"]

    @property
    def cam_id(self) -> str:
        return self._cam_id

    @property
    def offset(self) -> tuple[int, int]:
        return self._offset

    @classmethod
    def from_config(cls, config: Config) -> PtzClient:
        if config.ptz_username is None or config.ptz_password is None:
            raise PtzError("PTZ_USERNAME and PTZ_PASSWORD must be set in .env")
        return cls(
            origin=config.ptz_origin,
            cam_id=config.ptz_cam_id,
            username=config.ptz_username,
            password=config.ptz_password,
        )

    def login(self) -> str:
        login_url = f"{self._origin}/wp-login.php"
        camera_url = f"{self._origin}/my-camera/"
        self._session.get(login_url, timeout=20)
        response = self._session.post(
            login_url,
            data={
                "log": self._username,
                "pwd": self._password,
                "wp-submit": "Log In",
                "redirect_to": camera_url,
                "testcookie": "1",
                "rememberme": "forever",
            },
            timeout=20,
            allow_redirects=True,
        )
        if "wp-login.php" in response.url or "login_error" in response.text:
            raise PtzError("WordPress login failed")
        if not any(key.startswith("wordpress_logged_in_") for key in self._session.cookies.keys()):
            raise PtzError("WordPress login did not set a session cookie")

        page = self._session.get(camera_url, timeout=20)
        match = _NONCE_RE.search(page.text)
        if match is None:
            raise PtzError("logged in but /my-camera/ had no PTZ_NONCE")
        self._nonce = match.group(1)
        log.info("ptz session for cam %s", self._cam_id)
        return self._nonce

    def move(self, direction: str) -> dict[str, Any]:
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of: {', '.join(DIRECTIONS)}")
        if self._nonce is None:
            self.login()
        assert self._nonce is not None
        response = self._session.post(
            f"{self._origin}/wp-json/paws/v1/ptz",
            headers={
                "Content-Type": "application/json",
                "X-WP-Nonce": self._nonce,
                "Referer": f"{self._origin}/my-camera/",
            },
            json={"cam_id": self._cam_id, "direction": direction},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            raise PtzError(f"ptz {direction} rejected: {payload}")
        log.info("ptz %s ok", direction)
        return payload

    def goto(self, position: str) -> None:
        """Nudge the head to a named position and update the tracked offset.

        There is no absolute positioning and no working home command, so this is
        the inverse-tap walk done for you: the delta from wherever the counter
        says the head is, issued one tap at a time.
        """
        if position not in POSITIONS:
            raise ValueError(f"position must be one of: {', '.join(POSITIONS)}")

        target = POSITIONS[position]
        # Pan and tilt are independent, and every named position sits inside
        # pan [-1, 1] and tilt [-2, 1]. Walking one axis at a time therefore
        # only ever passes through offsets inside that same box, so no route
        # between two safe positions can drive the head into a stop.
        for axis, negative, positive in ((0, "left", "right"), (1, "down", "up")):
            delta = target[axis] - self._offset[axis]
            direction = positive if delta > 0 else negative
            for _ in range(abs(delta)):
                self.move(direction)
                step = _STEPS[direction]
                self._offset = (
                    self._offset[0] + step[0],
                    self._offset[1] + step[1],
                )

        log.info("ptz at %s %s", position, self._offset)


def main() -> None:
    parser = argparse.ArgumentParser(description="Move the Paws Hotel PTZ camera.")
    parser.add_argument(
        "command",
        choices=("check", *DIRECTIONS),
        help="check logs in only; the rest send one PTZ nudge",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    client = PtzClient.from_config(Config.from_env())
    if args.command == "check":
        client.login()
        print(f"logged in, cam {client.cam_id}, nonce ready")
        return
    if args.command == "home":
        # Kept because the hotel page has the button, but it does nothing on this
        # camera: pressed three times in a row it returned an identical frame
        # every time. The warning fires here rather than living only in the
        # README, so the next person to try it finds out immediately.
        log.warning("this camera ignores `home`; count taps and send the inverse instead")
    client.move(args.command)
    print(f"moved {args.command}")


if __name__ == "__main__":
    main()
