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

    @property
    def cam_id(self) -> str:
        return self._cam_id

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
