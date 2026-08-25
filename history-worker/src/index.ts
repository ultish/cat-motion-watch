/**
 * Private alert history for cat-motion-watch.
 *
 * The Python watcher POSTs a JPEG per alert to /ingest with a bearer token.
 * The owner browses them at /h/<VIEW_TOKEN>. R2 is the only store: the object
 * key carries the time and the custom metadata carries the rest, so there is
 * no database to keep in sync.
 */

export interface Env {
	ALERTS_BUCKET: R2Bucket;
	INGEST_TOKEN: string;
	VIEW_TOKEN: string;
	MAX_EVENTS?: string;
}

const ALERT_KINDS: readonly string[] = [
	'motion',
	'view_rebaselined',
	'view_differs',
	'view_matches',
];

/** One alert, as it round-trips through R2. */
interface AlertEvent {
	key: string;
	/** Canonical UTC ISO 8601, always `YYYY-MM-DDTHH:mm:ss.sssZ`. */
	timestamp: string;
	/** Free-form on read: an older object may carry a kind this build dropped. */
	kind: string;
	message: string;
}

const EVENT_PREFIX = 'events/';

/**
 * Keys are `events/<UTC ISO>-<8 hex>.jpg`. Date#toISOString is fixed width, so
 * lexicographic order over these keys is chronological order, which is what
 * both the history listing and the retention sweep rely on.
 */
function eventKey(when: Date): string {
	const suffix = Array.from(crypto.getRandomValues(new Uint8Array(4)))
		.map((byte) => byte.toString(16).padStart(2, '0'))
		.join('');
	return `${EVENT_PREFIX}${when.toISOString()}-${suffix}.jpg`;
}

/** The image route and the `?before=` cursor accept only keys of that exact
 * shape, which is what stops either from reaching an arbitrary bucket key. */
const EVENT_KEY_PATTERN =
	/^events\/\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z-[0-9a-f]{8}\.jpg$/;

/** The ISO timestamp is a fixed-width prefix of the key body, right after
 * `events/`, so no parsing is needed to pull it back out. */
function keyTimestamp(key: string): string {
	return key.slice(EVENT_PREFIX.length, EVENT_PREFIX.length + 24);
}

const ISO_TIMESTAMP = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/;

/** `?since=` / `?until=` only ever come from links this page generated
 * itself (see buildHref), so exact shape is all that is checked. */
function parseRangeParam(value: string | null): string | null {
	return value !== null && ISO_TIMESTAMP.test(value) ? value : null;
}

function buildHref(pathname: string, params: Record<string, string | null | undefined>): string {
	const search = new URLSearchParams();
	for (const [key, value] of Object.entries(params)) {
		if (value !== null && value !== undefined) search.set(key, value);
	}
	const qs = search.toString();
	return qs.length === 0 ? pathname : `${pathname}?${qs}`;
}

interface Bucket {
	startMs: number;
	endMs: number;
	count: number;
}

const HOUR_MS = 3_600_000;
const DAY_MS = 24 * HOUR_MS;
const BUCKET_WIDTHS_MS = [HOUR_MS, 3 * HOUR_MS, 6 * HOUR_MS, 12 * HOUR_MS, DAY_MS, 3 * DAY_MS, 7 * DAY_MS, 30 * DAY_MS];
const TARGET_BUCKETS = 36;

/** This is a single-owner app for a Melbourne household, so every displayed
 * time is fixed to Melbourne rather than guessing the visitor's timezone. */
const MELBOURNE_TZ = 'Australia/Melbourne';

function melbourne(ms: number, options: Intl.DateTimeFormatOptions): string {
	return new Intl.DateTimeFormat('en-AU', { timeZone: MELBOURNE_TZ, ...options }).format(new Date(ms));
}

/** Melbourne's UTC offset (AEST +10 / AEDT +11), read live so it tracks the
 * DST transition instead of being hardcoded to one or the other. */
function melbourneOffsetMs(ms: number): number {
	const parts = new Intl.DateTimeFormat('en-US', { timeZone: MELBOURNE_TZ, timeZoneName: 'shortOffset' }).formatToParts(
		new Date(ms),
	);
	const match = /GMT([+-]\d+)/.exec(parts.find((p) => p.type === 'timeZoneName')?.value ?? 'GMT+10');
	return (match ? Number(match[1]) : 10) * HOUR_MS;
}

function floorToMelbourneMidnight(ms: number): number {
	const offset = melbourneOffsetMs(ms);
	return Math.floor((ms + offset) / DAY_MS) * DAY_MS - offset;
}

/**
 * Buckets the full (unfiltered) history for the activity chart. Picks the
 * narrowest width off BUCKET_WIDTHS_MS that keeps the bar count under
 * TARGET_BUCKETS, so a short history reads hourly and a long one degrades
 * to daily or weekly automatically.
 *
 * Sub-day widths are whole hours, and Melbourne's UTC offset is always a
 * whole number of hours, so a UTC-epoch-aligned boundary already lands on a
 * Melbourne clock boundary too. Day-and-up widths instead align to Melbourne
 * local midnight, so a day's bar actually covers one Melbourne calendar day.
 */
function buildBuckets(keysOldestFirst: string[]): Bucket[] {
	const oldest = keysOldestFirst[0];
	const newest = keysOldestFirst[keysOldestFirst.length - 1];
	if (oldest === undefined || newest === undefined) return [];
	const firstMs = Date.parse(keyTimestamp(oldest));
	const lastMs = Date.parse(keyTimestamp(newest));
	if (Number.isNaN(firstMs) || Number.isNaN(lastMs)) return [];

	const span = Math.max(lastMs - firstMs, 1);
	let width = BUCKET_WIDTHS_MS[BUCKET_WIDTHS_MS.length - 1] ?? 30 * DAY_MS;
	for (const candidate of BUCKET_WIDTHS_MS) {
		if (Math.ceil(span / candidate) <= TARGET_BUCKETS) {
			width = candidate;
			break;
		}
	}

	const alignedFloor = (ms: number) => (width >= DAY_MS ? floorToMelbourneMidnight(ms) : Math.floor(ms / width) * width);
	const startMs = alignedFloor(firstMs);
	const endMs = alignedFloor(lastMs) + width;
	const buckets: Bucket[] = [];
	for (let t = startMs; t < endMs; t += width) buckets.push({ startMs: t, endMs: t + width, count: 0 });

	for (const key of keysOldestFirst) {
		const ms = Date.parse(keyTimestamp(key));
		if (Number.isNaN(ms)) continue;
		const idx = Math.floor((ms - startMs) / width);
		const bucket = buckets[idx];
		if (bucket !== undefined) bucket.count += 1;
	}
	return buckets;
}

const PAGE_SIZE = 24;
const DEFAULT_MAX_EVENTS = 2000;
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const MAX_MESSAGE_CHARS = 512;
const IMMUTABLE_CACHE = 'public, max-age=31536000, immutable';

export default {
	async fetch(request: Request, env: Env): Promise<Response> {
		const url = new URL(request.url);
		const [root, token, section, ...rest] = url.pathname.split('/').filter((s) => s.length > 0);

		if (request.method === 'POST' && root === 'ingest' && token === undefined) {
			return ingest(request, env);
		}

		if (request.method === 'GET' && root === 'h' && token !== undefined) {
			if (!secretEquals(decodeSegment(token), env.VIEW_TOKEN)) return notFound();
			if (section === undefined) return history(url, env);
			if (section === 'img' && rest.length > 0) {
				return image(decodeSegment(rest.join('/')), env);
			}
		}

		return notFound();
	},
} satisfies ExportedHandler<Env>;

async function ingest(request: Request, env: Env): Promise<Response> {
	const header = request.headers.get('Authorization') ?? '';
	const presented = header.startsWith('Bearer ') ? header.slice('Bearer '.length) : '';
	if (env.INGEST_TOKEN.length === 0 || !secretEquals(presented, env.INGEST_TOKEN)) {
		return text(401, 'unauthorized');
	}

	const kind = request.headers.get('X-Alert-Kind') ?? '';
	if (!ALERT_KINDS.includes(kind)) {
		return text(400, `X-Alert-Kind must be one of: ${ALERT_KINDS.join(', ')}`);
	}

	const rawTimestamp = request.headers.get('X-Alert-Timestamp');
	const when = rawTimestamp === null ? new Date() : new Date(rawTimestamp);
	if (Number.isNaN(when.getTime())) {
		return text(400, 'X-Alert-Timestamp must be an ISO 8601 datetime');
	}

	const message = (request.headers.get('X-Alert-Message') ?? '')
		.replace(/[\u0000-\u001f\u007f]/g, ' ')
		.slice(0, MAX_MESSAGE_CHARS);

	const body = new Uint8Array(await request.arrayBuffer());
	if (body.byteLength > MAX_UPLOAD_BYTES) return text(413, 'image too large');
	if (body[0] !== 0xff || body[1] !== 0xd8 || body[2] !== 0xff) {
		return text(400, 'request body must be JPEG bytes (SOI marker missing)');
	}

	const key = eventKey(when);
	await env.ALERTS_BUCKET.put(key, body, {
		httpMetadata: { contentType: 'image/jpeg', cacheControl: IMMUTABLE_CACHE },
		customMetadata: { kind, message, timestamp: when.toISOString() },
	});

	const evicted = await enforceRetention(env);
	return new Response(JSON.stringify({ key, evicted }) + '\n', {
		status: 201,
		headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' },
	});
}

/**
 * Trim the bucket back to the newest MAX_EVENTS objects. Runs after every
 * successful write, so a bucket that is already over the cap converges whether
 * the overshoot came from one burst or from lowering the cap.
 */
async function enforceRetention(env: Env): Promise<number> {
	const max = maxEvents(env);
	const keys = await listEventKeys(env.ALERTS_BUCKET);
	if (keys.length <= max) return 0;

	const excess = keys.slice(0, keys.length - max);
	for (let i = 0; i < excess.length; i += 1000) {
		await env.ALERTS_BUCKET.delete(excess.slice(i, i + 1000));
	}
	return excess.length;
}

function maxEvents(env: Env): number {
	const parsed = Number(env.MAX_EVENTS);
	return Number.isInteger(parsed) && parsed > 0 ? parsed : DEFAULT_MAX_EVENTS;
}

/** Every event key, oldest first. Bounded by MAX_EVENTS, so this is one or two
 * list calls in practice. */
async function listEventKeys(bucket: R2Bucket): Promise<string[]> {
	const keys: string[] = [];
	let cursor: string | undefined;
	do {
		const page = await bucket.list({ prefix: EVENT_PREFIX, limit: 1000, cursor });
		for (const object of page.objects) keys.push(object.key);
		cursor = page.truncated ? page.cursor : undefined;
	} while (cursor !== undefined);
	return keys;
}

async function history(url: URL, env: Env): Promise<Response> {
	const keysOldestFirst = await listEventKeys(env.ALERTS_BUCKET);
	const newestFirstAll = [...keysOldestFirst].reverse();

	const since = parseRangeParam(url.searchParams.get('since'));
	const until = parseRangeParam(url.searchParams.get('until'));
	// Lexicographic compare is correct here: both the key's embedded stamp and
	// since/until are always this page's own fixed-width ISO strings.
	const newestFirst = newestFirstAll.filter((key) => {
		const ts = keyTimestamp(key);
		if (since !== null && ts < since) return false;
		if (until !== null && ts >= until) return false;
		return true;
	});

	const before = url.searchParams.get('before');
	const cursor = before !== null && EVENT_KEY_PATTERN.test(before) ? before : null;
	// Descending keys, so the first key below the cursor is the next unseen
	// event whether or not the cursor object itself has since been evicted.
	const found = cursor === null ? 0 : newestFirst.findIndex((key) => key < cursor);
	const start = found === -1 ? newestFirst.length : found;

	const pageKeys = newestFirst.slice(start, start + PAGE_SIZE);
	const heads = await Promise.all(pageKeys.map((key) => env.ALERTS_BUCKET.head(key)));
	const events: AlertEvent[] = [];
	for (const object of heads) {
		if (object === null) continue;
		const meta = object.customMetadata ?? {};
		events.push({
			key: object.key,
			timestamp: meta.timestamp ?? object.uploaded.toISOString(),
			kind: meta.kind ?? 'unknown',
			message: meta.message ?? '',
		});
	}

	const rangeParams = { since, until };
	const last = pageKeys[pageKeys.length - 1];
	const olderHref =
		last !== undefined && start + PAGE_SIZE < newestFirst.length
			? buildHref(url.pathname, { ...rangeParams, before: last })
			: null;
	const newestHref = cursor !== null ? buildHref(url.pathname, rangeParams) : null;
	const clearHref = since !== null || until !== null ? buildHref(url.pathname, {}) : null;

	return new Response(
		renderHistory({
			events,
			totalAll: keysOldestFirst.length,
			totalFiltered: newestFirst.length,
			basePath: url.pathname,
			olderHref,
			newestHref,
			clearHref,
			isFirstPage: cursor === null,
			buckets: buildBuckets(keysOldestFirst),
			since,
			until,
		}),
		{
			headers: {
				'Content-Type': 'text/html; charset=utf-8',
				'Cache-Control': 'no-store',
				'Referrer-Policy': 'no-referrer',
				'X-Robots-Tag': 'noindex, nofollow',
			},
		},
	);
}

async function image(key: string, env: Env): Promise<Response> {
	if (!EVENT_KEY_PATTERN.test(key)) return notFound();

	const object = await env.ALERTS_BUCKET.get(key);
	if (object === null) return notFound();

	return new Response(object.body, {
		headers: {
			'Content-Type': 'image/jpeg',
			'Cache-Control': IMMUTABLE_CACHE,
			ETag: object.httpEtag,
			'X-Robots-Tag': 'noindex, nofollow',
		},
	});
}

/**
 * Compares without leaking how much of the token matched. Length is not
 * protected: timingSafeEqual rejects mismatched buffers, and token length is
 * not the secret.
 */
function secretEquals(presented: string, expected: string): boolean {
	const encoder = new TextEncoder();
	const a = encoder.encode(presented);
	const b = encoder.encode(expected);
	if (a.byteLength !== b.byteLength) return false;
	return crypto.subtle.timingSafeEqual(a, b);
}

function decodeSegment(segment: string): string {
	try {
		return decodeURIComponent(segment);
	} catch {
		return segment;
	}
}

function notFound(): Response {
	return text(404, 'not found');
}

function text(status: number, body: string): Response {
	return new Response(body + '\n', {
		status,
		headers: { 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store' },
	});
}

function escapeHtml(value: string): string {
	return value
		.replace(/&/g, '&amp;')
		.replace(/</g, '&lt;')
		.replace(/>/g, '&gt;')
		.replace(/"/g, '&quot;')
		.replace(/'/g, '&#39;');
}

// Short enough to sit beside the timestamp on one line at the card width.
const KIND_LABELS: Record<string, string> = {
	motion: 'motion',
	view_rebaselined: 'view reset',
	view_differs: 'differs',
	view_matches: 'matches',
	// Kept so the objects already in R2 from the sweep-era build still read as
	// something. Nothing writes these any more; see the app's README on why the
	// presence alerts they came from could not be trusted.
	cat_missing: 'missing (retired)',
	cat_returned: 'returned (retired)',
};

const STYLES = `
:root {
  --bg: #f4f4f1; --card: #ffffff; --fg: #1b1b19; --muted: #6d6d66;
  --line: #e0e0da; --shade: #eeeee9;
  --motion: #4a6fa5; --differs: #b0602a; --matches: #4c7a4a; --reset: #6d6d66;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #141413; --card: #1e1e1c; --fg: #e9e9e4; --muted: #9a9a91;
    --line: #2f2f2b; --shade: #262623;
    --motion: #8fb0dd; --differs: #e0a06a; --matches: #92c48f; --reset: #9a9a91;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 1.5rem 1rem 3rem; background: var(--bg); color: var(--fg);
  font: 15px/1.5 ui-sans-serif, -apple-system, "Segoe UI", Roboto, sans-serif;
}
main { max-width: 1100px; margin: 0 auto; }
header { display: flex; align-items: baseline; gap: .75rem; flex-wrap: wrap;
  border-bottom: 1px solid var(--line); padding-bottom: .75rem; margin-bottom: 1.5rem; }
h1 { font-size: 1.1rem; margin: 0; font-weight: 600; letter-spacing: .01em; }
.count { color: var(--muted); font-size: .85rem; }
.grid { display: grid; gap: 1rem; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
.card a { display: block; background: var(--shade); line-height: 0; }
.card img { width: 100%; height: 170px; object-fit: cover; }
.meta { padding: .7rem .8rem .8rem; }
.head { display: flex; align-items: center; justify-content: space-between; gap: .5rem; min-width: 0; }
.when { font-variant-numeric: tabular-nums; font-size: .9rem; font-weight: 600;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kind { flex: none; white-space: nowrap; font-size: .72rem; letter-spacing: .04em;
  text-transform: uppercase; color: var(--kind, var(--muted)); border: 1px solid currentColor;
  border-radius: 999px; padding: .05rem .45rem; }
.kind-motion { --kind: var(--motion); }
.kind-view_differs { --kind: var(--differs); }
.kind-view_matches { --kind: var(--matches); }
.kind-view_rebaselined { --kind: var(--reset); }
.msg { color: var(--muted); font-size: .85rem; margin-top: .3rem; overflow-wrap: anywhere; }
.empty { color: var(--muted); padding: 3rem 0; text-align: center; }
nav { margin-top: 2rem; display: flex; gap: 1rem; justify-content: center; }
nav a { color: var(--fg); text-decoration: none; border: 1px solid var(--line);
  background: var(--card); border-radius: 999px; padding: .4rem 1rem; font-size: .85rem; }
nav a:hover { border-color: var(--muted); }
.live { color: var(--returned); font-size: .7rem; letter-spacing: .06em;
  text-transform: uppercase; font-weight: 600; }
.chart-wrap { margin-bottom: 1.5rem; }
.chart { width: 100%; height: 90px; display: block; overflow: visible; }
.chart .bar rect { fill: var(--motion); opacity: .75; transition: opacity .1s; cursor: pointer; }
.chart .bar:hover rect { opacity: 1; }
.chart .bar-active rect { fill: var(--differs); opacity: 1; }
.chart rect.bar-empty { fill: var(--line); }
.chart-axis { position: relative; height: 1.1rem; margin-top: .3rem; font-size: .72rem;
  color: var(--muted); font-variant-numeric: tabular-nums; }
.chart-axis span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.filter-note { color: var(--muted); font-size: .85rem; margin: -.5rem 0 1.25rem;
  display: flex; gap: .6rem; align-items: baseline; flex-wrap: wrap; }
.filter-note a { color: var(--fg); }
.thumb { cursor: zoom-in; }
.sentinel { height: 1px; }
.lightbox { position: fixed; inset: 0; background: rgba(10, 10, 9, .86); z-index: 100;
  display: flex; align-items: center; justify-content: center; padding: 4vh 4vw; }
.lightbox[hidden] { display: none; }
.lightbox img { max-width: 100%; max-height: 100%; border-radius: 10px;
  box-shadow: 0 20px 60px rgba(0, 0, 0, .5); }
.to-top { position: fixed; right: 1.25rem; bottom: 1.25rem; width: 2.75rem; height: 2.75rem;
  border-radius: 999px; border: 1px solid var(--line); background: var(--card); color: var(--fg);
  font-size: 1.15rem; line-height: 1; cursor: pointer; box-shadow: 0 4px 16px rgba(0, 0, 0, .18); }
.to-top[hidden] { display: none; }
.to-top:hover { border-color: var(--muted); }
`;

// Shared by every page: time localisation, the click-to-zoom lightbox, the
// back-to-top button, and scroll-driven loading of older pages. Infinite
// scroll works by refetching this same worker's own server-rendered HTML for
// the "older" href already computed by buildHref() and lifting the .card
// elements out of it — no separate JSON endpoint needed.
const COMMON_SCRIPT = `
function localizeTimes() {
  for (const el of document.querySelectorAll("time[datetime]")) {
    const d = new Date(el.dateTime);
    if (!isNaN(d)) el.textContent = d.toLocaleString("en-AU", {
      timeZone: "Australia/Melbourne",
      month: "short", day: "2-digit",
      hour: "2-digit", minute: "2-digit", second: "2-digit",
      hour12: false
    });
  }
}

function openLightbox(href, alt) {
  const lb = document.getElementById("lightbox");
  if (!lb) return;
  const img = lb.querySelector("img");
  img.src = href;
  img.alt = alt;
  lb.hidden = false;
  document.body.style.overflow = "hidden";
}
function closeLightbox() {
  const lb = document.getElementById("lightbox");
  if (!lb || lb.hidden) return;
  lb.hidden = true;
  lb.querySelector("img").src = "";
  document.body.style.overflow = "";
}
function wireLightbox() {
  document.querySelectorAll("a.thumb:not([data-wired])").forEach(function (a) {
    a.dataset.wired = "1";
    a.addEventListener("click", function (e) {
      // Let modifier-clicks and middle-clicks behave like a normal link
      // (open in a new tab) instead of being swallowed by the lightbox.
      if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      const img = a.querySelector("img");
      openLightbox(a.dataset.full, img ? img.alt : "");
    });
  });
}

function setupBackToTop() {
  const btn = document.getElementById("to-top");
  if (!btn) return;
  const update = function () { btn.hidden = window.scrollY < 400; };
  window.addEventListener("scroll", update, { passive: true });
  update();
  btn.addEventListener("click", function () {
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
}

// Auto-loads the next "older" page as the sentinel at the bottom of the grid
// scrolls into view, appending its cards to this page's grid in place.
function setupInfiniteScroll() {
  const sentinel = document.getElementById("scroll-sentinel");
  const grid = document.querySelector(".grid");
  if (!sentinel) return;
  document.querySelectorAll("nav .older-link").forEach(function (a) { a.remove(); });

  let hrefEl = sentinel;
  let loading = false;
  const observer = new IntersectionObserver(function (entries) {
    if (!entries[0].isIntersecting) return;
    loadMore();
  }, { rootMargin: "1000px 0px" });

  async function loadMore() {
    const href = hrefEl.dataset.olderHref;
    if (!href || loading) return;
    loading = true;
    try {
      const res = await fetch(href, { cache: "no-store" });
      if (!res.ok) return;
      const doc = new DOMParser().parseFromString(await res.text(), "text/html");
      const nextSentinel = doc.getElementById("scroll-sentinel");
      const newCards = doc.querySelectorAll(".grid .card");
      if (grid) {
        newCards.forEach(function (card) { grid.appendChild(card); });
      }
      hrefEl.dataset.olderHref = nextSentinel ? nextSentinel.dataset.olderHref || "" : "";
      localizeTimes();
      wireLightbox();
      if (!hrefEl.dataset.olderHref) observer.disconnect();
    } finally {
      loading = false;
    }
  }

  if (sentinel.dataset.olderHref) observer.observe(sentinel);
}

(function () {
  const lb = document.getElementById("lightbox");
  if (lb) lb.addEventListener("click", function (e) { if (e.target === lb) closeLightbox(); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") closeLightbox(); });
})();

localizeTimes();
wireLightbox();
setupBackToTop();
setupInfiniteScroll();
`;

// Newest page only. Refetches page 1 and prepends any card the polled HTML
// has that this page doesn't (by key), so a tab left open picks up new
// alerts without disturbing whatever the visitor has already scrolled in via
// setupInfiniteScroll.
const LIVE_EXTRA = `
function markLive() {
  const count = document.querySelector(".count");
  if (count && !count.querySelector(".live")) {
    const tag = document.createElement("span");
    tag.className = "live";
    tag.textContent = "live";
    count.append(" ", tag);
  }
}
async function poll() {
  if (document.hidden) return;
  try {
    const res = await fetch(location.pathname + location.search, { cache: "no-store" });
    if (!res.ok) return;
    const doc = new DOMParser().parseFromString(await res.text(), "text/html");
    const next = doc.querySelector("main");
    const cur = document.querySelector("main");
    if (!next || !cur) return;
    if (next.dataset.newest === cur.dataset.newest && next.dataset.total === cur.dataset.total) return;
    cur.dataset.newest = next.dataset.newest;
    cur.dataset.total = next.dataset.total;
    const curCount = cur.querySelector(".count");
    const nextCount = next.querySelector(".count");
    if (curCount && nextCount) curCount.innerHTML = nextCount.innerHTML;

    const grid = cur.querySelector(".grid");
    const seen = new Set(Array.from(grid ? grid.querySelectorAll(".card") : []).map(function (c) { return c.dataset.key; }));
    const fresh = Array.from(next.querySelectorAll(".grid .card")).filter(function (c) { return !seen.has(c.dataset.key); });
    if (grid && fresh.length > 0) {
      fresh.reverse().forEach(function (c) { grid.prepend(c); });
    } else if (!grid && fresh.length > 0) {
      // First alert ever: page was rendered with the empty state, which has
      // no grid to prepend into, so just take the freshly rendered <main>.
      cur.replaceWith(next);
    }
    localizeTimes();
    wireLightbox();
    markLive();
  } catch (e) {}
}
markLive();
document.addEventListener("visibilitychange", function () {
  if (!document.hidden) poll();
});
(async function loop() {
  while (true) {
    await new Promise(function (r) { setTimeout(r, 4000); });
    await poll();
  }
})();
`;

const TIME_FMT: Intl.DateTimeFormatOptions = { hour: '2-digit', minute: '2-digit', hour12: false };
const DAY_FMT: Intl.DateTimeFormatOptions = { day: '2-digit', month: 'short' };
const CARD_TIME_FMT: Intl.DateTimeFormatOptions = {
	month: 'short',
	day: '2-digit',
	hour: '2-digit',
	minute: '2-digit',
	second: '2-digit',
	hour12: false,
};

function formatLabel(ms: number, widthMs: number): string {
	return widthMs < DAY_MS ? melbourne(ms, TIME_FMT) : melbourne(ms, DAY_FMT);
}

function formatRange(startMs: number, endMs: number, widthMs: number): string {
	if (widthMs < DAY_MS) {
		return `${melbourne(startMs, DAY_FMT)} ${melbourne(startMs, TIME_FMT)}–${melbourne(endMs, TIME_FMT)}`;
	}
	return `${melbourne(startMs, DAY_FMT)} – ${melbourne(endMs, DAY_FMT)}`;
}

function formatFilterRange(since: string | null, until: string | null): string {
	if (since === null || until === null) return 'all time';
	const sinceMs = Date.parse(since);
	const untilMs = Date.parse(until);
	const sameDay = melbourne(sinceMs, DAY_FMT) === melbourne(untilMs, DAY_FMT);
	return sameDay
		? `${melbourne(sinceMs, DAY_FMT)} ${melbourne(sinceMs, TIME_FMT)}–${melbourne(untilMs, TIME_FMT)}`
		: `${melbourne(sinceMs, DAY_FMT)} ${melbourne(sinceMs, TIME_FMT)} – ${melbourne(untilMs, DAY_FMT)} ${melbourne(untilMs, TIME_FMT)}`;
}

/**
 * The activity chart: one bar per bucket over the whole (unfiltered) history,
 * each an SVG <a> to that bucket's since/until range so clicking filters the
 * grid below with no script required. Empty buckets are a plain unlinked
 * sliver. The currently active range, if any, is highlighted.
 */
function renderChart(buckets: Bucket[], basePath: string, since: string | null, until: string | null): string {
	const first = buckets[0];
	if (first === undefined) return '';
	const max = Math.max(...buckets.map((b) => b.count), 1);
	const widthMs = first.endMs - first.startMs;
	const labelEvery = Math.max(Math.ceil(buckets.length / 6), 1);

	const bars = buckets
		.map((b, i) => {
			const x = (i + 0.1).toFixed(2);
			if (b.count === 0) return `<rect class="bar-empty" x="${x}" y="99" width="0.8" height="1"></rect>`;

			const h = Math.max((b.count / max) * 100, 4).toFixed(2);
			const y = (100 - Number(h)).toFixed(2);
			const sinceIso = new Date(b.startMs).toISOString();
			const untilIso = new Date(b.endMs).toISOString();
			const isActive = since === sinceIso && until === untilIso;
			const href = buildHref(basePath, { since: sinceIso, until: untilIso });
			const title = `${formatRange(b.startMs, b.endMs, widthMs)} — ${b.count} event${b.count === 1 ? '' : 's'}`;
			return `<a href="${escapeHtml(href)}" class="bar${isActive ? ' bar-active' : ''}"><title>${escapeHtml(title)}</title><rect x="${x}" y="${y}" width="0.8" height="${h}" rx="0.12"></rect></a>`;
		})
		.join('\n');

	const labels = buckets
		.map((b, i) => (i % labelEvery === 0 ? `<span style="left:${(((i + 0.5) / buckets.length) * 100).toFixed(2)}%">${escapeHtml(formatLabel(b.startMs, widthMs))}</span>` : ''))
		.join('');

	return `<div class="chart-wrap">
<svg class="chart" viewBox="0 0 ${buckets.length} 100" preserveAspectRatio="none" role="img" aria-label="Alert activity over time">
${bars}
</svg>
<div class="chart-axis">${labels}</div>
</div>`;
}

function renderHistory(page: {
	events: AlertEvent[];
	totalAll: number;
	totalFiltered: number;
	basePath: string;
	olderHref: string | null;
	newestHref: string | null;
	clearHref: string | null;
	isFirstPage: boolean;
	buckets: Bucket[];
	since: string | null;
	until: string | null;
}): string {
	const cards = page.events
		.map((event) => {
			// Encoded per segment, so the key's own slash stays a real path
			// separator. A whole-key encodeURIComponent would emit %2F, which
			// intermediaries are free to normalise or reject.
			const path = event.key.split('/').map(encodeURIComponent).join('/');
			const href = `${page.basePath}/img/${path}`;
			const kindClass = /^[a-z_]+$/.test(event.kind) ? ` kind-${event.kind}` : '';
			const label = KIND_LABELS[event.kind] ?? event.kind;
			return `<article class="card" data-key="${escapeHtml(event.key)}">
<a href="${escapeHtml(href)}" class="thumb" data-full="${escapeHtml(href)}"><img src="${escapeHtml(href)}" alt="${escapeHtml(event.kind.replace(/_/g, ' '))} alert" loading="lazy"></a>
<div class="meta">
<div class="head">
<span class="when"><time datetime="${escapeHtml(event.timestamp)}" title="${escapeHtml(event.timestamp)}">${escapeHtml(melbourne(Date.parse(event.timestamp), CARD_TIME_FMT))}</time></span>
<span class="kind${kindClass}">${escapeHtml(label)}</span>
</div>
${event.message === '' ? '' : `<div class="msg">${escapeHtml(event.message)}</div>`}
</div>
</article>`;
		})
		.join('\n');

	const links: string[] = [];
	if (page.newestHref !== null) links.push(`<a href="${escapeHtml(page.newestHref)}">&larr; Newest</a>`);
	// Progressive-enhancement fallback for no-JS visitors; setupInfiniteScroll
	// removes it and loads further pages automatically instead.
	if (page.olderHref !== null) links.push(`<a class="older-link" href="${escapeHtml(page.olderHref)}">Older &rarr;</a>`);

	const newest = page.events[0]?.key ?? '';
	const isFiltered = page.since !== null || page.until !== null;
	const countText = isFiltered ? `${page.totalFiltered} of ${page.totalAll} stored` : `${page.totalAll} stored`;
	const filterNote =
		page.clearHref !== null
			? `<div class="filter-note">Showing ${escapeHtml(formatFilterRange(page.since, page.until))} <a href="${escapeHtml(page.clearHref)}">Clear filter</a></div>`
			: '';

	return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<meta name="referrer" content="no-referrer">
<title>Cat cam alerts</title>
<style>${STYLES}</style>
</head>
<body>
<main data-live="${page.isFirstPage ? '1' : '0'}" data-newest="${escapeHtml(newest)}" data-total="${page.totalFiltered}">
<header>
<h1>Cat cam alerts</h1>
<span class="count">${countText}</span>
</header>
${renderChart(page.buckets, page.basePath, page.since, page.until)}
${filterNote}
${
		page.events.length === 0
			? `<p class="empty">${isFiltered ? 'No alerts in this range.' : 'No alerts yet.'}</p>`
			: `<div class="grid">\n${cards}\n</div>`
	}
<div id="scroll-sentinel" class="sentinel" data-older-href="${escapeHtml(page.olderHref ?? '')}"></div>
${links.length === 0 ? '' : `<nav>${links.join('')}</nav>`}
</main>
<div id="lightbox" class="lightbox" hidden><img alt=""></div>
<button id="to-top" class="to-top" type="button" aria-label="Back to top" hidden>&uarr;</button>
<script>${COMMON_SCRIPT}${page.isFirstPage ? LIVE_EXTRA : ''}</script>
</body>
</html>
`;
}
