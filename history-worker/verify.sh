#!/usr/bin/env bash
# End-to-end proof against a real `wrangler dev` with Miniflare's local R2.
# No Cloudflare login, no network, no account resources. Run: ./verify.sh
set -uo pipefail
# Job control so each `wrangler dev` gets its own process group: killing the
# wrangler node process alone leaves its workerd child alive, and the orphan
# holds Miniflare's SQLite lock until the next start dies with SQLITE_BUSY.
set -m

cd "$(dirname "$0")"
PORT="${PORT:-8788}"
BASE="http://127.0.0.1:$PORT"
WORK="$(mktemp -d)"
JPEG="$WORK/probe.jpg"
DEV_PID=""
FAILURES=0

kill_tree() {
	[ -n "$DEV_PID" ] && kill -- "-$DEV_PID" 2>/dev/null
	local pids
	pids=$(lsof -ti "tcp:$PORT" 2>/dev/null)
	[ -n "$pids" ] && kill $pids 2>/dev/null
	return 0
}

cleanup() {
	kill_tree
	rm -rf "$WORK"
}
trap cleanup EXIT

check() {
	local name="$1" want="$2" got="$3"
	if [ "$want" = "$got" ]; then
		printf 'PASS  %-46s %s\n' "$name" "$got"
	else
		printf 'FAIL  %-46s want=%s got=%s\n' "$name" "$want" "$got"
		FAILURES=$((FAILURES + 1))
	fi
}

contains() {
	local name="$1" needle="$2" file="$3"
	if grep -qF -- "$needle" "$file"; then
		printf 'PASS  %-46s found %s\n' "$name" "$needle"
	else
		printf 'FAIL  %-46s missing %s\n' "$name" "$needle"
		FAILURES=$((FAILURES + 1))
	fi
}

start_dev() {
	kill_tree
	npx wrangler dev --port "$PORT" --ip 127.0.0.1 --persist-to "$WORK/state" "$@" >"$WORK/dev.log" 2>&1 &
	DEV_PID=$!
	for _ in $(seq 1 60); do
		if [ "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/__ping")" = "404" ]; then return 0; fi
		perl -e 'select(undef,undef,undef,0.5)'
	done
	echo "wrangler dev did not become ready; log follows:" >&2
	cat "$WORK/dev.log" >&2
	exit 1
}

stop_dev() {
	kill_tree
	wait "$DEV_PID" 2>/dev/null
	DEV_PID=""
	for _ in $(seq 1 20); do
		lsof -ti "tcp:$PORT" >/dev/null 2>&1 || return 0
		perl -e 'select(undef,undef,undef,0.25)'
	done
}

# Independent oracle: wrangler's own local-explorer view of the bucket, so
# object counts are not read back through the code under test.
bucket_keys() {
	curl -s "$BASE/cdn-cgi/local/explorer/api/r2/buckets/cat-cam-alerts/objects" |
		grep -o 'events/[^"]*\.jpg' | sort
}

ingest() {
	local token="$1" kind="$2" stamp="$3" message="$4"
	curl -s -X POST "$BASE/ingest" \
		-H "Authorization: Bearer $token" \
		-H "X-Alert-Kind: $kind" \
		-H "X-Alert-Timestamp: $stamp" \
		-H "X-Alert-Message: $message" \
		-H 'Content-Type: image/jpeg' \
		--data-binary "@$JPEG" \
		-o "$WORK/ingest.body" -w '%{http_code}'
}

echo '=== 0. static config guards ==='
if grep -nEi '^[[:space:]]*(routes?|zone_id|zone_name)[[:space:]]*=' wrangler.toml; then
	echo 'FAIL  wrangler.toml declares a domain route'
	FAILURES=$((FAILURES + 1))
else
	echo 'PASS  wrangler.toml declares no route/zone (workers.dev only)'
fi
if grep -nEi '[a-z0-9-]+\.(com|au|net|org|dev)\.au|spacedogs' wrangler.toml; then
	echo 'FAIL  wrangler.toml references a custom domain'
	FAILURES=$((FAILURES + 1))
else
	echo 'PASS  wrangler.toml references no custom domain'
fi
if grep -nE '^[[:space:]]*(INGEST_TOKEN|VIEW_TOKEN)[[:space:]]*=' wrangler.toml; then
	echo 'FAIL  a token is committed in wrangler.toml [vars]; deploy would overwrite the secret'
	FAILURES=$((FAILURES + 1))
else
	echo 'PASS  no token in wrangler.toml [vars]'
fi
npx tsc --noEmit && echo 'PASS  tsc --noEmit' || { echo 'FAIL  tsc --noEmit'; FAILURES=$((FAILURES + 1)); }

[ -f .dev.vars ] || cp .dev.vars.example .dev.vars
INGEST_TOKEN=$(grep '^INGEST_TOKEN=' .dev.vars | cut -d= -f2-)
VIEW_TOKEN=$(grep '^VIEW_TOKEN=' .dev.vars | cut -d= -f2-)

base64 -d >"$JPEG" <<'JPEG_B64'
/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0a
HBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAABAAAAAAAA
AAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AKp//2Q==
JPEG_B64
SENT_SHA=$(shasum -a 256 <"$JPEG" | cut -d' ' -f1)

echo
echo '=== 1. wrangler dev boots local-only, no login ==='
start_dev
grep -q 'R2 Bucket *local' "$WORK/dev.log" &&
	echo 'PASS  ALERTS_BUCKET bound in local mode' ||
	{ echo 'FAIL  R2 not bound locally'; FAILURES=$((FAILURES + 1)); }
grep -q 'env.MAX_EVENTS ("2000")' "$WORK/dev.log" &&
	echo 'PASS  MAX_EVENTS default 2000 from wrangler.toml' ||
	{ echo 'FAIL  MAX_EVENTS not 2000'; FAILURES=$((FAILURES + 1)); }

echo
echo '=== 2. POST /ingest with a valid token ==='
STAMP='2026-08-20T09:15:03.421Z'
MESSAGE='0.53% of frame moved at (12,34) 56x78'
check 'ingest status' 201 "$(ingest "$INGEST_TOKEN" motion "$STAMP" "$MESSAGE")"
cat "$WORK/ingest.body"
KEY=$(grep -o 'events/[^"]*\.jpg' "$WORK/ingest.body")
check 'key is under events/ with a sortable ISO stamp' "events/$STAMP" "${KEY%-*}"
check 'object exists in R2' "$KEY" "$(bucket_keys)"

echo
echo '=== 3. POST /ingest with wrong or missing token ==='
BEFORE=$(bucket_keys | wc -l | tr -d ' ')
check 'wrong token' 401 "$(ingest "${INGEST_TOKEN}X" motion "$STAMP" nope)"
check 'prefix of the real token' 401 "$(ingest "${INGEST_TOKEN:0:9}" motion "$STAMP" nope)"
check 'no Authorization header' 401 "$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/ingest" \
	-H 'X-Alert-Kind: motion' --data-binary "@$JPEG")"
check 'nothing written by the rejected posts' "$BEFORE" "$(bucket_keys | wc -l | tr -d ' ')"
check 'valid token, body that is not a JPEG' 400 "$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/ingest" \
	-H "Authorization: Bearer $INGEST_TOKEN" -H 'X-Alert-Kind: motion' --data-binary 'not-an-image')"
check 'valid token, unknown alert kind' 400 "$(ingest "$INGEST_TOKEN" wat "$STAMP" nope)"
check 'the retired sweep-era kind is no longer accepted' 400 \
	"$(ingest "$INGEST_TOKEN" cat_missing "$STAMP" nope)"
check 'valid token, unparseable timestamp' 400 "$(ingest "$INGEST_TOKEN" motion 'yesterday-ish' nope)"
check 'still nothing written' "$BEFORE" "$(bucket_keys | wc -l | tr -d ' ')"

echo
echo '=== 4. GET /h/<VIEW_TOKEN> renders the alert ==='
check 'history status' 200 "$(curl -s -o "$WORK/hist.html" -w '%{http_code}' "$BASE/h/$VIEW_TOKEN")"
contains 'timestamp in HTML' "$STAMP" "$WORK/hist.html"
contains 'kind in HTML' 'kind-motion' "$WORK/hist.html"
contains 'message in HTML' "$MESSAGE" "$WORK/hist.html"
contains 'image link in HTML' '/img/events/' "$WORK/hist.html"
contains 'noindex' 'noindex' "$WORK/hist.html"
contains 'dark mode' 'prefers-color-scheme: dark' "$WORK/hist.html"
contains 'newest-page live flag' 'data-live="1"' "$WORK/hist.html"
contains 'newest fingerprint' 'data-newest="events/' "$WORK/hist.html"
contains 'stored count fingerprint' 'data-total="1"' "$WORK/hist.html"
contains 'polls the same page' 'fetch(location.pathname' "$WORK/hist.html"

echo
echo '=== 4b. the view-watcher alert kinds round-trip ==='
# Deliberately older than every other fixture, so the retention section below
# still evicts down to the events it chose rather than to these.
n=1
for kind in view_rebaselined view_differs view_matches; do
	check "$kind accepted" 201 \
		"$(ingest "$INGEST_TOKEN" "$kind" "2026-08-19T0$n:00:00.000Z" "$kind sample")"
	n=$((n + 1))
done
check 'view page still renders' 200 \
	"$(curl -s -o "$WORK/views.html" -w '%{http_code}' "$BASE/h/$VIEW_TOKEN")"
for kind in view_rebaselined view_differs view_matches; do
	contains "$kind styled in HTML" "kind-$kind" "$WORK/views.html"
done
contains 'view reset labelled' 'view reset' "$WORK/views.html"

echo
echo '=== 5. GET /h/<wrong token> is a plain 404 ==='
curl -s -o "$WORK/wrong.txt" -w '%{http_code}\n' "$BASE/h/${VIEW_TOKEN}X" >"$WORK/wrong.code"
check 'wrong view token' 404 "$(cat "$WORK/wrong.code")"
check 'body says nothing about the real path' 'not found' "$(cat "$WORK/wrong.txt")"

echo
echo '=== 6. GET /h/<token>/img/<key> ==='
check 'image status, correct token' 200 "$(curl -s -o "$WORK/got.jpg" -D "$WORK/got.hdr" -w '%{http_code}' "$BASE/h/$VIEW_TOKEN/img/$KEY")"
check 'JPEG SOI magic bytes' 'ffd8ff' "$(od -An -tx1 -N3 "$WORK/got.jpg" | tr -d ' \n')"
check 'bytes are identical to what was posted' "$SENT_SHA" "$(shasum -a 256 <"$WORK/got.jpg" | cut -d' ' -f1)"
contains 'content type' 'Content-Type: image/jpeg' "$WORK/got.hdr"
contains 'immutable caching' 'Cache-Control: public, max-age=31536000, immutable' "$WORK/got.hdr"
check 'image, wrong view token' 404 "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/h/${VIEW_TOKEN}X/img/$KEY")"
check 'key outside events/' 404 "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/h/$VIEW_TOKEN/img/secrets/id_rsa")"
check 'traversal out of events/' 404 "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/h/$VIEW_TOKEN/img/events%2F..%2Fsecret.jpg")"
check 'key not matching the generated shape' 404 "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/h/$VIEW_TOKEN/img/events/anything.jpg")"

echo
echo '=== 7b. activity chart and since/until filtering ==='
# Reuses the 4 events already in R2: the section-2 motion alert on 2026-08-20
# and the three section-4b view_* alerts on 2026-08-19.
contains 'chart renders on the unfiltered page' 'class="chart"' "$WORK/views.html"

FILTER_CODE=$(curl -s -o "$WORK/filtered.html" -w '%{http_code}' -G "$BASE/h/$VIEW_TOKEN" \
	--data-urlencode 'since=2026-08-20T00:00:00.000Z' \
	--data-urlencode 'until=2026-08-20T23:59:59.999Z')
check 'filtered page status' 200 "$FILTER_CODE"
contains 'filtered page keeps the in-range alert' '2026-08-20T09:15:03.421Z' "$WORK/filtered.html"
check 'filtered page drops an out-of-range alert' absent \
	"$(grep -qF '2026-08-19T01:00:00.000Z' "$WORK/filtered.html" && echo present || echo absent)"
contains 'filtered page shows the narrowed count' '1 of 4 stored' "$WORK/filtered.html"
contains 'filtered page offers a clear-filter link' 'Clear filter' "$WORK/filtered.html"

CLEAR_HREF=$(grep -oE 'href="/h/[^"]*">Clear filter' "$WORK/filtered.html" | sed 's/href="//;s/".*//')
check 'clear-filter link points back to the unfiltered page' "/h/$VIEW_TOKEN" "$CLEAR_HREF"

BAR_HREF=$(grep -oE 'href="/h/[^"]*since=[^"]*until=[^"]*"' "$WORK/views.html" | head -1 | sed 's/href="//;s/"$//;s/&amp;/\&/g')
check 'chart bar link renders the history page' 200 \
	"$(curl -s -o /dev/null -w '%{http_code}' "$BASE$BAR_HREF")"

echo
echo '=== 8. unknown paths and methods are 404, never 500 ==='
for probe in / /nonsense /ingest/extra /h /favicon.ico /h/ /img/events/x.jpg; do
	check "GET $probe" 404 "$(curl -s -o /dev/null -w '%{http_code}' "$BASE$probe")"
done
check 'GET /ingest (wrong method)' 404 "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/ingest")"
check 'POST /h/<token> (wrong method)' 404 "$(curl -s -o /dev/null -w '%{http_code}' -X POST "$BASE/h/$VIEW_TOKEN")"
grep -q 'Uncaught\|Internal Server Error' "$WORK/dev.log" &&
	{ echo 'FAIL  worker threw during the run'; FAILURES=$((FAILURES + 1)); } ||
	echo 'PASS  no unhandled exception in the dev log'

stop_dev

echo
echo '=== 7. retention evicts the oldest, restarted with MAX_EVENTS=3 ==='
start_dev --var MAX_EVENTS:3
for n in 1 2 3 4 5 6; do
	code=$(ingest "$INGEST_TOKEN" motion "2026-08-21T0$n:00:00.000Z" "burst $n")
	echo "  ingest $n -> $code $(cat "$WORK/ingest.body")"
done
KEPT=$(bucket_keys)
check 'bucket trimmed to MAX_EVENTS' 3 "$(echo "$KEPT" | wc -l | tr -d ' ')"
check 'kept the newest three' \
	'events/2026-08-21T04:00:00.000Z events/2026-08-21T05:00:00.000Z events/2026-08-21T06:00:00.000Z' \
	"$(echo "$KEPT" | sed 's/-[0-9a-f]\{8\}\.jpg$//' | tr '\n' ' ' | sed 's/ $//')"
check 'the first ingest is gone' absent "$(echo "$KEPT" | grep -qF "$KEY" && echo present || echo absent)"
curl -s -o "$WORK/hist2.html" "$BASE/h/$VIEW_TOKEN"
contains 'history page agrees on the count' '>3 stored<' "$WORK/hist2.html"
check 'evicted image now 404s' 404 "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/h/$VIEW_TOKEN/img/$KEY")"

NEWEST=$(echo "$KEPT" | tail -1)
curl -s -o "$WORK/page2.html" "$BASE/h/$VIEW_TOKEN?before=$NEWEST"
check 'cursor page skips the newest event' absent \
	"$(grep -qF "${NEWEST#events/}" "$WORK/page2.html" && echo present || echo absent)"
contains 'cursor page still shows an older event' '2026-08-21T05:00:00.000Z' "$WORK/page2.html"
contains 'cursor page links back to newest' '&larr; Newest' "$WORK/page2.html"
contains 'cursor page is not live' 'data-live="0"' "$WORK/page2.html"
check 'cursor page does not poll' absent \
	"$(grep -qF 'fetch(location.pathname' "$WORK/page2.html" && echo present || echo absent)"
stop_dev

echo
if [ "$FAILURES" -eq 0 ]; then
	echo "ALL CHECKS PASSED"
else
	echo "$FAILURES CHECK(S) FAILED"
fi
exit "$FAILURES"
