# cat-motion-watch

Watches a MediaMTX WHEP stream of the cat's enclosure and alerts on motion and
on the cat going missing. Every alert prints to the terminal, saves a JPEG
snapshot, and optionally pushes to your phone via ntfy and to a private web
history.

Presence works by sweeping the camera through six calibrated positions every few
minutes and comparing each view against a stored photo of that view with the
enclosure empty. **It does nothing until you run `python capture_baselines.py`
yourself at a moment the enclosure is genuinely empty.** Read **Presence** before
running that command; running it with the cat inside is worse than not running it
at all.

## Install

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This is a small install now. A clean virtualenv built from `requirements.txt`
measures 239 MB. It used to be 1.2 GB, because presence detection ran on
`ultralytics`, which pulls in PyTorch. That is gone; see **Presence** below for
why. opencv is back to the headless build, since nothing here opens a window.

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

## Presence

Presence asks one question every few minutes: does the enclosure look any
different from how it looks when she is not in it?

A sweep drives the camera through all six calibrated positions, grabs one settled
frame at each, and compares it against `baselines/<position>.jpg`, a photo of that
same view with the enclosure empty. If any position differs by more than
`PRESENCE_OCCUPANCY_AREA_FRACTION`, she has been found. If no sweep finds her
anywhere for `PRESENCE_ABSENT_TIMEOUT_SECONDS`, you get a "Cat missing" alert.

This cannot tell a cat from any other new object, and it does not try to. Nothing
changing at any of six known-good angles for a quarter of an hour is a good
enough reason to go and look, which is the feature actually being asked for.

### You have to capture the baselines yourself

```
python capture_baselines.py          # writes baselines/*.jpg
python capture_baselines.py --check  # sweeps and prints diffs, writes nothing
```

Run it **only at a moment you have confirmed the enclosure is empty**, such as
during a cleaning break. Every frame it saves becomes the definition of "nothing
here". Run it with the cat inside and you teach the detector that her presence is
the normal state, after which the missing alert can never fire and you get no
warning that anything is wrong.

Until all six files exist, `watch.py` says so once at startup and skips presence
entirely. It does not guess. Motion detection is unaffected either way.

### Why not YOLO

Presence used to be YOLOv8n on every frame. It was removed, not disabled, because
it cannot detect this cat at all. Verified live twice, once at night on infrared
and once in daylight on colour: confidence 0.006 to 0.038, against 0.78 on a
plain control photo of the same cat.

The cause is structural rather than a lighting or threshold problem. The
enclosure's window furniture has wooden mullions that cut her into disconnected
fragments, so a shape-based detector has no coherent silhouette to find. That is
true at every position and every time of day, so no threshold and no amount of
panning fixes it. Do not reintroduce it.

## PTZ

Two facts about this camera's PTZ were expensive to learn. Both are load-bearing.

**The `home` command is broken.** It silently does nothing; pressed three times
in a row it returned an identical frame every time. The only way back to a known
framing is to count taps and issue the exact inverse. `ptz.py` warns you if you
run `python ptz.py home` anyway.

**Taps are relative nudges that can silently hit a stop.** There is no absolute
positioning and nothing reports where the head is pointing. A tap into a
mechanical limit still answers `{"ok": true}` and does not move: a third `down`
tap from home returns a frame identical to the second. So position is tracked as
an integer `(pan, tilt)` tap offset in `ptz.py`, and only these six positions are
known safe:

| Position | Taps from home | What it shows |
|---|---|---|
| `home` | none | default framing |
| `up1` | 1x up | closer view of the window perch |
| `down1` | 1x down | floor bed/drawer area |
| `down2` | 2x down | full floor: litter box and food/water bowls |
| `left1` | 1x left | left-panned window view |
| `right1` | 1x right | right-panned window view |

`PtzClient.goto("down2")` walks the delta from wherever the counter says the head
is. A name outside that table raises before any tap is sent. Do not add a seventh
entry without moving the real camera and looking at what comes back.

The tracked offset assumes the camera is at home when the process starts. A
manual `python ptz.py left` between runs invalidates that until you undo it.

### The camera creeps, and it has not been solved

Measured on 2026-08-21 across two consecutive sweeps: every position came back
about **35 px to the right** of where the previous sweep saw it, even though the
sweep's taps net to exactly zero on both axes. Over two sweeps the drift totalled
78 px. One pan tap is roughly 125 to 183 px, so the error is a fraction of a tap
and cannot be corrected by tapping.

This matters because it lands directly on the occupancy check. A framing shift of
that size scores 0.13 to 0.18 against a stored baseline, while a cat-sized object
composited into a frame scores 0.030. **The drift is larger than the signal.**
Left alone, every position reads "occupied" on every sweep, and the missing alert
never fires.

`SweepResult.all_occupied` catches the symptom, since one cat cannot be at six
positions at once, and `watch.py` logs a warning telling you to recapture. That
turns a silent failure into a loud one. It does not fix it.

Aligning each frame to its baseline by template matching before diffing was
tried: it cuts the error from 0.177 to about 0.055, confidently (match peak 0.90
to 0.97), but that is still above the cat signal, and this lens has enough barrel
distortion that a pan is not a pure translation. It was not shipped, because it
cannot be honestly calibrated until real empty baselines exist. **Whoever picks
this up next should start here.**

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
nudge, same as a click. The JSON reply is `{ "ok": true }` on success, including
when the nudge hit a stop and nothing moved.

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
  disable, which also disables presence sweeps. `watch.py` now does move the
  camera, once per `PRESENCE_SWEEP_INTERVAL_SECONDS`.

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

Object detection is not the follow-up here. It was tried and removed; see
**Why not YOLO**.

Presence detection is wired up and verified mechanically, but has never produced
a real alert, because that needs baselines captured while the enclosure is
actually empty and that moment has not happened yet. The camera creep described
under **PTZ** is an open problem that has to be solved before the alerts can be
trusted.

Motion detection is skipped for the roughly 25 seconds each sweep takes. The
picture is being slewed on purpose during that window, so there is nothing there
worth detecting, but a real event that happens mid-sweep will be missed.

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
