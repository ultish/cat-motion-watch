from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from types import TracebackType
from urllib.parse import urljoin

import numpy as np
import requests
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError

log = logging.getLogger(__name__)

TRACK_TIMEOUT_SECONDS = 30.0


class WhepStream:
    def __init__(self, whep_url: str) -> None:
        self._whep_url = whep_url
        self._pc = RTCPeerConnection()
        self._resource_url: str | None = None
        self._track: MediaStreamTrack | None = None

    async def __aenter__(self) -> WhepStream:
        try:
            await self.connect()
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def connect(self) -> None:
        loop = asyncio.get_running_loop()
        track_ready: asyncio.Future[MediaStreamTrack] = loop.create_future()

        @self._pc.on("track")
        def on_track(track: MediaStreamTrack) -> None:
            if not track_ready.done():
                track_ready.set_result(track)

        @self._pc.on("connectionstatechange")
        def on_connection_state_change() -> None:
            log.info("connection state: %s", self._pc.connectionState)

        self._pc.addTransceiver("video", direction="recvonly")
        await self._pc.setLocalDescription(await self._pc.createOffer())

        log.info("posting offer to %s", self._whep_url)
        response = await asyncio.to_thread(
            requests.post,
            self._whep_url,
            data=self._pc.localDescription.sdp,
            headers={"Content-Type": "application/sdp"},
            timeout=15,
        )
        response.raise_for_status()
        log.info("got answer, %d bytes, status %d", len(response.text), response.status_code)

        location = response.headers.get("Location")
        if location:
            # MediaMTX returns a relative Location such as /sd24/whep/<uuid>,
            # so it has to be resolved against the endpoint before DELETE.
            self._resource_url = urljoin(self._whep_url, location)
            log.info("session resource: %s", self._resource_url)
        else:
            log.warning("no Location header, the session cannot be deleted on exit")

        await self._pc.setRemoteDescription(
            RTCSessionDescription(sdp=response.text, type="answer")
        )
        self._track = await asyncio.wait_for(track_ready, timeout=TRACK_TIMEOUT_SECONDS)
        log.info("receiving %s track", self._track.kind)

    async def frames(self) -> AsyncIterator[np.ndarray]:
        if self._track is None:
            raise RuntimeError("connect() must run before frames()")
        while True:
            try:
                frame = await self._track.recv()
            except MediaStreamError:
                # aiortc raises this for every end of stream, including the
                # ordinary ones: ICE consent expiring, the server restarting,
                # the wifi dropping. None of those are this program crashing,
                # so the iterator ends and the caller decides what to do next.
                log.info("track ended, no more frames on this session")
                return
            yield frame.to_ndarray(format="bgr24")

    async def close(self) -> None:
        resource_url, self._resource_url = self._resource_url, None
        if resource_url is not None:
            try:
                response = await asyncio.to_thread(
                    requests.delete, resource_url, timeout=10
                )
                log.info("deleted session %s, status %d", resource_url, response.status_code)
            except Exception:
                log.exception("could not delete session %s", resource_url)
        await self._pc.close()
