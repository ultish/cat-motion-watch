"""Optional VAAPI hardware h264 decoding, for Linux boxes with a capable GPU.

aiortc builds its decoder as a bare `av.CodecContext.create("h264", "r")` and
offers no hook for configuring one, so the only way to put a hwaccel on it is to
replace `H264Decoder.__init__` from out here.

Off unless VAAPI_DEVICE names a render node. Every way this can fail is a
warning and a fall back to software decode, because a box that cannot do it
should still watch the cat.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

import av
from aiortc.codecs.h264 import H264Decoder
from av.codec.hwaccel import HWAccel, hwdevices_available

log = logging.getLogger(__name__)

REBUILD_HINT = (
    "The PyPI wheel is built without VAAPI. Install the ffmpeg dev libraries, "
    f"then rebuild av against them: pip install --no-binary av "
    f"--force-reinstall av=={av.__version__}"
)


def _hw_context(device: str) -> av.CodecContext:
    return av.CodecContext.create(
        "h264",
        "r",
        hwaccel=HWAccel("vaapi", device=device, allow_software_fallback=True),
    )


def _rejection(device: str) -> str | None:
    """Why this box cannot VAAPI-decode on `device`, or None if it can."""
    # This has to come first. Asked for a device type it was not built with,
    # PyAV resolves "vaapi" to no type at all and then matches whatever hardware
    # config the codec does have, which on a Mac is VideoToolbox. Naming the
    # device type is not enough to be sure we get that device type.
    available = hwdevices_available()
    if "vaapi" not in available:
        return (
            f"av {av.__version__} was built without VAAPI "
            f"(the hardware it can reach: {', '.join(available) or 'none'}). "
            + REBUILD_HINT
        )

    if not Path(device).exists():
        return (
            "there is no such device on this machine "
            "(expected a render node like /dev/dri/renderD128)"
        )

    # Worth its own branch because libva reports being unable to open the node
    # as a bare EINVAL, which reads like a broken device rather than the group
    # membership it usually is.
    if not os.access(device, os.R_OK | os.W_OK):
        return (
            f"this process cannot open it (running as uid {os.getuid()}). A render "
            "node is normally root:render, so the user needs to be in that group: "
            "sudo usermod -aG render $USER, then log in again. Under systemd, add "
            "SupplementaryGroups=render to the unit"
        )

    try:
        context = _hw_context(device)
    except Exception as error:
        return f"opening it for VAAPI h264 decode failed: {error!r}"

    # PyAV swallows NotImplementedError when the codec itself has no hardware
    # config for the device type and quietly leaves the context on software, so
    # a context that constructed is not yet proof of anything.
    if not context.is_hwaccel:
        return (
            f"av {av.__version__} can reach VAAPI but has no VAAPI h264 decoder. "
            + REBUILD_HINT
        )

    return None


def _hw_decoder_init(device: str) -> Callable[[H264Decoder], None]:
    warned = False

    def __init__(self: H264Decoder) -> None:
        nonlocal warned
        try:
            self.codec = _hw_context(device)
        except Exception as error:
            if not warned:
                warned = True
                log.warning(
                    "VAAPI on %s worked at startup but not now (%r), "
                    "so this session and every one after it decodes in software",
                    device,
                    error,
                )
            self.codec = av.CodecContext.create("h264", "r")

    return __init__


def enable_vaapi_decode(device: str) -> bool:
    """Point aiortc's h264 decoding at `device`, and report whether it took."""
    rejection = _rejection(device)
    if rejection is not None:
        log.warning(
            "VAAPI_DEVICE=%s, but %s. Falling back to software decode.",
            device,
            rejection,
        )
        return False

    H264Decoder.__init__ = _hw_decoder_init(device)
    log.info("decoding h264 on the GPU, via VAAPI on %s", device)
    return True
