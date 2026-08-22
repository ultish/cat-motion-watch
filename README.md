# cat-motion-watch

Watches a MediaMTX WHEP stream of the cat's enclosure and alerts on motion and
on the view changing. Every alert prints to the terminal, saves a JPEG snapshot,
and optionally pushes to your phone via ntfy and to a private web history.

The second signal is **not presence detection**, and the difference matters. It
answers "does the picture still look like the picture we last anchored on", not
"is the cat there". Read **View matching** for what it can and cannot tell you.
There is nothing to set up: it anchors on whatever is in frame when it starts.

## Install

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This is a small install now. A clean virtualenv built from `requirements.txt`
measures 239 MB. It used to be 1.2 GB, because presence detection ran on
`ultralytics`, which pulls in PyTorch. That is gone; see **Why not YOLO** below
for why. opencv is back to the headless build, since nothing here opens a window.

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

## Hardware decoding (optional, off by default)

Turning h264 into numpy arrays is nearly all of this app's CPU. On hana-server,
the Linux box that runs it, `watch.py` sits at 194% of one core, 49% of a
four-core machine, and does almost nothing else. That is not a problem there:
the package measures 48°C and never throttles. It is just more CPU than the job
deserves.

On a Linux box with an Intel or AMD GPU, VAAPI can do that decode on the GPU
instead. Set `VAAPI_DEVICE` to the render node to turn it on. Leave it unset,
which is the default, and not one line of behaviour changes: `watch.py` never
calls into any of this, and aiortc's decoder is left exactly as it ships.

**Leave it unset everywhere except a box you have deliberately prepared.** It
does nothing on macOS, and nothing on a Linux box whose `av` came from the PyPI
wheel, because that wheel is built with CUDA and without VAAPI. Both of those,
and a missing device, and a device this process has no permission to open, are
each one warning at startup naming the specific reason, after which the app runs
on software decode exactly as it always has. There is no configuration of this
setting that stops the cat being watched.

### Making a box capable

Four one-time steps, all on the box itself.

1. Install the ffmpeg development libraries:

   ```
   sudo apt install libavcodec-dev libavdevice-dev libavfilter-dev \
                    libavformat-dev libavutil-dev libswresample-dev libswscale-dev
   ```

2. Rebuild `av` from source against them. This is a recompile of the pinned
   version, not an upgrade, and it takes about two minutes:

   ```
   pip install --no-binary av --force-reinstall av==17.1.0
   ```

   Confirm it took: `python -c "from av.codec.hwaccel import hwdevices_available;
   print(hwdevices_available())"` must list `vaapi`. The PyPI wheel lists
   `cuda` but not `vaapi`, which is the whole reason for this step.

3. Give the process permission to open the render node. It is normally
   `root:render` and mode 660, so the user needs that group:

   ```
   sudo usermod -aG render $USER
   ```

   Then log in again. Under systemd, add `SupplementaryGroups=render` to the
   unit instead and reload. Skipping this is the easiest way to get this wrong,
   because libva reports being unable to open the node as a bare
   `Invalid argument`.

4. Set `VAAPI_DEVICE=/dev/dri/renderD128` in `.env`, matching whatever
   `ls /dev/dri/` actually shows.

Startup then logs `decoding h264 on the GPU, via VAAPI on /dev/dri/renderD128`.
Anything else is the warning, and software decode.

### What this is not

It is not a fix for anything. Nothing here was slow, dropping frames, or
overheating; `--debug` reports a steady 14.9 fps on software decode, which is
the rate the camera sends. This only exists to hand work to a chip that is
sitting idle anyway.

The saving on hana-server has **not been measured**, because nothing there is
in the `render` group yet and that needs a password this project's tooling does
not have. Until someone runs step 3 and measures it the same way the 194%
above was measured, treat the benefit as unquantified. Everything else in this
section is confirmed on that box: `av` is rebuilt with VAAPI, and the fallback
path is verified against the live camera.

## View matching

### What this signal actually claims

It says **"the view differs from the one we last confirmed"**. It does not say
the cat is missing, and the alert wording deliberately never uses that word.

A "differs" alert can mean she left. It can equally mean she moved to a different
visible spot, that a blanket was folded, that a bowl was moved, or that the light
changed. Nothing here distinguishes those. If you want to know where she is, look
at the attached photo; the alert is a reason to look, not an answer.

This is a weaker signal than the presence detection it replaces, and it was
adopted knowing that. What it has going for it is that it can actually be
computed. See **Why not empty-enclosure baselines** below.

### How it works

One frozen reference frame, `BASELINE_PATH`, and two questions asked of every
frame against it.

**Has the camera moved?** Measured as the *total* changed area of the frame, and
compared to `VIEW_REPOSITION_FRACTION`. It has to hold for
`VIEW_REPOSITION_HOLD_SECONDS`, so a single spike is ignored. A cat crossing the
frame is over in a second or two; a camera that has been repointed differs from
its old reference for as long as it stays there, and that persistence is as much
of the test as the magnitude is.

**Does the view still match?** Measured as the *largest single* changed region,
against `VIEW_DIFFERS_AREA_FRACTION`, and sustained for
`VIEW_DIFFERS_HOLD_SECONDS` before it fires. It fires once on the transition,
never per frame, and fires again when the view goes back to matching.

Two different measures because they are two different questions. One object
arriving or leaving is one blob, so the largest region is the right measure of
it. A camera move lands the whole scene somewhere new, but the enclosure's
shelves and mullions cut that difference into many contours, so the largest one
is only an unpredictable slice of it. Measured on this camera on 2026-08-21, six
real one-tap repositions span **13.7% to 71.9%** by largest blob and **38.6% to
67.2%** by total area. The 13.7% frame is a real reposition that no
largest-blob threshold could catch without also catching the cat.

### Settling and rebaselining

Once a reposition is detected, a quiet period of `VIEW_SETTLE_SECONDS` has to
elapse before anything is adopted. Any further reposition-sized change restarts
it, because someone may still be adjusting the camera.

Settling is measured against a **recent frame, not against the baseline**. This
is the part that is easy to get wrong. A camera parked somewhere new differs from
its old baseline permanently, so "wait until it stops differing from the
baseline" is a timer that resets forever and never fires. What settling actually
asks is whether the picture has stopped changing, which is a question about
recent frames.

When it settles, the current frame becomes the new baseline, is written to
`BASELINE_PATH`, and you get a **"Camera view reset"** alert with that exact
photo attached. That notification is not optional decoration: it is the only way
to know when and to what the app re-anchored, and without it a "differs" alert
later would be uninterpretable.

The file is written encode-then-rename, so it is always either one complete frame
or the previous one, and it is reloaded on restart. A restart does not
rebaseline, and does not re-alert.

Motion detection is switched off while the camera is being repointed, since a
reposition makes most of the frame differ and would otherwise arrive as a burst
of "Cat motion" alerts.

### Where the thresholds come from

Measured on this camera on 2026-08-21, against real frames:

| What | Total changed area | Source |
|---|---|---|
| Untouched camera, cat asleep | up to **0.07%** | 2278 consecutive live frames |
| Cat-sized movement | up to **8%** | today's real motion events |
| Smallest real one-tap reposition | **38.6%** | live, third party moved it |
| Other real one-tap repositions | 55.7% to 67.2% | five stored position pairs |
| Live reposition, mid-slew peak | up to **93%** | live recordings |

`VIEW_REPOSITION_FRACTION` defaults to **0.25**. That is 1.5x below the smallest
real reposition measured and over 3x above the largest real cat-sized change, on
a gap that spans a factor of five. It is a floor with margin on both sides, not a
round number.

`config.py` **refuses** a value at or below 0.10 rather than merely warning. A
threshold inside the cat's range would rebaseline every time she crossed the
frame, silently anchoring onto a moving cat and destroying the signal.

### Why not empty-enclosure baselines

The previous design swept the camera through six calibrated positions and
compared each against a stored photo of that position with the enclosure empty.
It was deleted, not fixed.

Its premise was a photo that cannot be taken. Pepper is boarding continuously for
two months, so there is no moment in that window when the enclosure is empty to
photograph. Everything built on top of it, the drift correction and the solidity
gate, was an attempt to rescue a detector whose one required input does not
exist. Do not rebuild it.

It had a second, independent problem that this design absorbs rather than fights.
The camera has no absolute positioning, `home` is a no-op (see **PTZ**), and it
does not return to the same framing after a sweep: measured at about 35px of
rightward creep per sweep, which is larger than the signal being looked for. On
top of that, **anyone can move this camera at any time**: staff, or any viewer
of the public `/my-camera/` page. Two snapshots from 2026-08-20, at 21:13:20 and
21:14:24, are of visibly different framings, and no code in this repo could move
the camera on that date. There is no framing to hold, so this design stops trying
to hold one.

### Why not YOLO

The second signal used to be YOLOv8n on every frame. It was removed, not disabled, because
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
tap from home returns a frame identical to the second. So there is no way to ask
where the camera is aimed, and no way to confirm a nudge did anything except by
looking at the picture.

**Nothing in this repo moves the camera.** `ptz.py` is a manual tool, for you to
nudge the framing by hand. `watch.py` only ever watches. It used to sweep; see
**Why not empty-enclosure baselines**.

**Other people move it too.** Staff, and any viewer of the public `/my-camera/`
page, can repoint it whenever they like, and they do: it was repositioned three
times in the hour of 2026-08-21 17:00 alone, observed live and by nobody here.
This is why the app adopts the current view instead of defending a chosen one.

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
- `PTZ_USERNAME` / `PTZ_PASSWORD` must be set together. They are only ever read
  by `ptz.py`, the manual CLI. `watch.py` does not use them and never moves the
  camera, so leaving both blank costs you nothing but the CLI.

The nonce is session-scoped and is not a secret to store. The site runs Limit
Login Attempts Reloaded (`llar_login_flow` cookie), so do not hammer failed
logins. There is no 2FA on this account today; a captcha or Cloudflare challenge
would break scripted login.

`PtzClient` in `ptz.py` is the implementation. Offline request-shape checks live
in `verify_offline.py`. Config redacts `ptz_password` in `repr()`.

## Checks

`python verify_offline.py` exercises the config parsing, detectors, view
matching, notifiers and session teardown without touching the network or
publishing to a real ntfy topic. 26 checks.

The view-matching checks run against `enclosure_frame()`, not `textured_frame()`.
That is not a style preference. `textured_frame()` is blurred noise, and blurred
noise shifted sideways still matches itself, so a reposition modelled through it
measures 0.00% and every threshold in this app would look correct no matter what
it was set to. `enclosure_frame()` has structure at the scale the real enclosure
has it. If you add a check about the camera moving, use that one.

`history-worker/verify.sh` boots a local Worker against Miniflare R2 and checks
ingest, auth, the history page, retention, and that the view alert kinds
round-trip. No Cloudflare login required.

`python capture_debug.py` refreshes `debug/sdXX.jpg` for every MediaMTX path
`sd01`–`sd32` (WHEP, first decoded frame). `debug/` is gitignored.

Neither harness moves the camera, and neither needs it to be pointed anywhere in
particular.

## Known limits

This is raw frame-difference motion detection, nothing more. It fires on the cat,
on staff walking past, on a shadow moving across the enclosure, and on the lights
changing. It has no idea what it is looking at, so do not read an alert as "a
person entered".

Object detection is not the follow-up here. It was tried and removed; see
**Why not YOLO**.

View matching cannot tell you why the view changed. "Differs from last known
view" covers the cat leaving, the cat moving to another visible spot, and a
blanket being folded, and it has no way to rank them. Read it as a reason to look
at the photo, never as "the cat is gone".

A reposition still costs one false "Cat motion" alert at its leading edge. Motion
detection is suppressed only once the reposition has been *confirmed*, which by
design takes `VIEW_REPOSITION_HOLD_SECONDS`, and the motion detector fires within
the first frames of the slew. The 20-second motion cooldown holds it to one. This
was left alone rather than fixed by delaying motion detection, which would slow
down every real alert to tidy up a rare one.

If a reposition leaves the camera pointed somewhere useless, the app will anchor
on that view and keep comparing against it. Nothing here detects a bad framing
and nothing here moves the camera to recover one; that is deliberate and out of
scope. Fix it by hand with `python ptz.py`, and the app will re-anchor on its
own once the picture settles.

Nothing detects the case where the view is repointed and then repointed *back*
within the settle window. The timer restarts on each move, so it re-anchors on
wherever the picture actually came to rest, which is the intended behaviour, but
you get one "Camera view reset" alert for what a person would call no net
change.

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
