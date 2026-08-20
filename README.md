# cat-motion-watch

Watches a MediaMTX WHEP stream of the cat's enclosure and alerts on motion and
on the cat leaving the frame. Every alert prints to the terminal, saves a JPEG
snapshot, and optionally pushes to your phone via ntfy and to a private web
history.

## Install

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Budget disk and time for this. Presence detection pulls in `ultralytics`, which
pulls in PyTorch, and that dwarfs the rest of the app: the virtualenv measured
238 MB before and 1.2 GB after, so about 1 GB of the install exists purely to
answer "is the cat in frame". PyTorch alone is 529 MB. The YOLOv8n weights are a
further 6.2 MB, downloaded to `yolov8n.pt` on the first run rather than shipped.

`ultralytics` also depends on `opencv-python`, which installs into the same
`cv2/` directory as the `opencv-python-headless` this project used to pin. Both
cannot coexist, so `requirements.txt` now pins the non-headless build, which is
the one that actually ends up on disk.

## Configure

```
cp .env.example .env
```

Then edit `.env`. Every setting has a working default except `NTFY_TOPIC`, which
you must set yourself to get phone alerts, and the history pair
`HISTORY_URL` / `HISTORY_INGEST_TOKEN` if you want the private photo archive.
Read the comments in `.env.example` first: ntfy topics are public, so the name
has to be random and unguessable.

The history Worker lives in `history-worker/`. It publishes only to
`*.workers.dev` and must not be attached to a real domain (in particular not
`spacedogs.com.au`).

## Run

```
python watch.py
```

`--debug` adds a frame-count and fps heartbeat every five seconds, which is the
quickest way to confirm frames really are decoding. Ctrl+C tears the WHEP session
down cleanly.

Move the camera with `python ptz.py` — see **PTZ** below.

## PTZ

The point of this is cat detection, not a general remote. Presence (`presence.py`,
YOLOv8n, COCO class 15) only sees what is in the current frame. If the cat has
walked off-axis, a pan might bring him back. That hunt is **not built**:
`watch.py` never calls `PtzClient`. Whether a search sweep is worth it is TBD —
YOLO already misses him when he is sitting behind the white crate in the
enclosure, and no amount of panning will invent a visible cat. Same for the
window panel, where an unobstructed cat scores 0.54–0.78 but through the glass
he tops out around 0.038. Do not lower `PRESENCE_CONFIDENCE_THRESHOLD` to chase
those; it is a visibility problem.

Until that is decided, PTZ is a manual CLI for framing experiments.

The enclosure camera is `sd24`. Video is the WHEP stream on
`https://spr.pawshotel.au/sd24/whep`. Pan/tilt is a different host: the WordPress
site at `https://sprlive.pawshotel.au/my-camera/`. Do not put PTZ routes or
credentials on `spacedogs.com.au`, and do not put the WordPress password in the
history Worker.

`ptz.py` does the same thing the hotel page does in the browser:

1. POST username/password to `https://sprlive.pawshotel.au/wp-login.php`
2. GET `/my-camera/` and scrape `var PTZ_NONCE = "..."` (a `wp_rest` nonce)
3. POST `https://sprlive.pawshotel.au/wp-json/paws/v1/ptz` with
   `Content-Type: application/json`, `X-WP-Nonce: <nonce>`, cookies from the
   login, and body `{"cam_id":"sd24","direction":"<dir>"}`

Directions: `up`, `down`, `left`, `right`, `home`. The page also repeats a
direction every 400ms while a button is held; one CLI invocation is a single
nudge, same as a click. The JSON reply is `{ "ok": true }` on success.

```
python ptz.py check    # login + scrape nonce, do not move
python ptz.py down
python ptz.py up
python ptz.py left
python ptz.py right
python ptz.py home
```

Env (gitignored `.env`; see `.env.example`):

- `PTZ_ORIGIN` default `https://sprlive.pawshotel.au`
- `PTZ_CAM_ID` default `sd24`
- `PTZ_USERNAME` / `PTZ_PASSWORD` must be set together. Leave both blank to
  disable. `watch.py` does not move the camera; only this CLI does. Do not
  auto-hunt from the watcher until the crate/occlusion question is settled.

The nonce is session-scoped and is not a secret to store. The site runs Limit
Login Attempts Reloaded (`llar_login_flow` cookie), so do not hammer failed
logins. There is no 2FA on this account today; a captcha or Cloudflare challenge
would break scripted login.

`PtzClient` in `ptz.py` is the implementation. Offline request-shape checks live
in `verify_offline.py`. Config redacts `ptz_password` in `repr()`.

## Checks

`python verify_offline.py` exercises the config parsing, detector, notifiers and
session teardown without touching the network or publishing to a real ntfy topic.

`history-worker/verify.sh` boots a local Worker against Miniflare R2 and checks
ingest, auth, the history page, and retention. No Cloudflare login required.

## Known limits

This is raw frame-difference motion detection, nothing more. It fires on the cat,
on staff walking past, on a shadow moving across the enclosure, and on the lights
changing. It has no idea what it is looking at, so do not read an alert as "a
person entered".

If the false positives get annoying, the natural follow-up is an object-detection
pass such as YOLOv8n behind a `classify(frame, bbox) -> str | None` hook, filling
in the `label` field that `MotionEvent` already carries.

YOLO presence misses the cat when he is not a clear side-on blob: behind the
white crate, or only visible through the enclosure window panel (scores ≤0.038
vs 0.54–0.78 in the open). PTZ exists so a later session can try a search sweep
to find him when he has left the frame. It is not wired to `watch.py` and may
not help when he is occluded in-place. See **PTZ**.

For the first second or two of every run, aiortc logs a burst of `H264Decoder()
failed to decode, skipping package` warnings. This is normal. A WHEP subscriber
joins an H264 stream already in progress, so it receives frames that reference a
keyframe it never saw. aiortc asks the server for a fresh keyframe and decoding
starts once it arrives. The warnings stop on their own; if they do not, and the
fps heartbeat stays at zero, then something is genuinely wrong.

The default `MOTION_AREA_FRACTION` was calibrated against this camera at night,
where it runs in infrared and the picture is black and white. Daylight brings
colour, harder shadows and moving sunlight, all of which can push the noise floor
up. If you get daytime false alerts, raise the threshold rather than assuming the
detector is broken.

On macOS, startup prints two `objc[...] Class AVFFrameReceiver/AVFAudioReceiver is
implemented in both ...` warnings, because opencv and av each bundle their own
copy of libavdevice. Neither library uses those code paths here. The warning is
harmless and can be ignored.
