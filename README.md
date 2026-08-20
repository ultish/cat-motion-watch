# cat-motion-watch

Watches a MediaMTX WHEP stream of the cat's enclosure and alerts on motion. Every
alert prints to the terminal, raises a macOS notification, saves a JPEG snapshot,
and optionally pushes to your phone via ntfy.

## Install

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configure

```
cp .env.example .env
```

Then edit `.env`. Every setting has a working default except `NTFY_TOPIC`, which
you must set yourself to get phone alerts. Read the comments in `.env.example`
first: ntfy topics are public, so the name has to be random and unguessable.

## Run

```
python watch.py
```

`--debug` adds a frame-count and fps heartbeat every five seconds, which is the
quickest way to confirm frames really are decoding. Ctrl+C tears the WHEP session
down cleanly.

## Checks

`python verify_offline.py` exercises the config parsing, detector, notifiers and
session teardown without touching the network or publishing to a real ntfy topic.

## Known limits

This is raw frame-difference motion detection, nothing more. It fires on the cat,
on staff walking past, on a shadow moving across the enclosure, and on the lights
changing. It has no idea what it is looking at, so do not read an alert as "a
person entered".

If the false positives get annoying, the natural follow-up is an object-detection
pass such as YOLOv8n behind a `classify(frame, bbox) -> str | None` hook, filling
in the `label` field that `MotionEvent` already carries.

On macOS, startup prints two `objc[...] Class AVFFrameReceiver/AVFAudioReceiver is
implemented in both ...` warnings, because opencv and av each bundle their own
copy of libavdevice. Neither library uses those code paths here. The warning is
harmless and can be ignored.
