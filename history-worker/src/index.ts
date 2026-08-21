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
	const newestFirst = (await listEventKeys(env.ALERTS_BUCKET)).reverse();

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

	const last = pageKeys[pageKeys.length - 1];
	const olderHref =
		last !== undefined && start + PAGE_SIZE < newestFirst.length
			? `${url.pathname}?before=${encodeURIComponent(last)}`
			: null;

	return new Response(
		renderHistory({
			events,
			total: newestFirst.length,
			basePath: url.pathname,
			olderHref,
			isFirstPage: cursor === null,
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
`;

// Renders the stored UTC instant in the reader's own timezone. The server text
// is a correct fallback, so the page still reads fine with scripting off.
const LOCALIZE_TIMES = `
function localizeTimes() {
  for (const el of document.querySelectorAll("time[datetime]")) {
    const d = new Date(el.dateTime);
    if (!isNaN(d)) el.textContent = d.toLocaleString(undefined, {
      month: "short", day: "2-digit",
      hour: "2-digit", minute: "2-digit", second: "2-digit"
    });
  }
}
localizeTimes();
`;

// Newest page only. Refetches the same HTML and swaps <main> when the
// newest key or the stored count changes, so a tab left open picks up
// ingest without a manual refresh. Older/cursor pages stay still.
const LIVE_PAGE = `
function localizeTimes() {
  for (const el of document.querySelectorAll("time[datetime]")) {
    const d = new Date(el.dateTime);
    if (!isNaN(d)) el.textContent = d.toLocaleString(undefined, {
      month: "short", day: "2-digit",
      hour: "2-digit", minute: "2-digit", second: "2-digit"
    });
  }
}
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
    const res = await fetch(location.pathname, { cache: "no-store" });
    if (!res.ok) return;
    const doc = new DOMParser().parseFromString(await res.text(), "text/html");
    const next = doc.querySelector("main");
    const cur = document.querySelector("main");
    if (!next || !cur) return;
    if (next.dataset.newest === cur.dataset.newest && next.dataset.total === cur.dataset.total) return;
    cur.replaceWith(next);
    localizeTimes();
    markLive();
  } catch (e) {}
}
localizeTimes();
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

function renderHistory(page: {
	events: AlertEvent[];
	total: number;
	basePath: string;
	olderHref: string | null;
	isFirstPage: boolean;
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
			return `<article class="card">
<a href="${escapeHtml(href)}"><img src="${escapeHtml(href)}" alt="${escapeHtml(event.kind.replace(/_/g, ' '))} alert" loading="lazy"></a>
<div class="meta">
<div class="head">
<span class="when"><time datetime="${escapeHtml(event.timestamp)}" title="${escapeHtml(event.timestamp)}">${escapeHtml(event.timestamp.replace('T', ' ').replace(/\.\d{3}Z$/, ' UTC'))}</time></span>
<span class="kind${kindClass}">${escapeHtml(label)}</span>
</div>
${event.message === '' ? '' : `<div class="msg">${escapeHtml(event.message)}</div>`}
</div>
</article>`;
		})
		.join('\n');

	const links: string[] = [];
	if (!page.isFirstPage) links.push(`<a href="${escapeHtml(page.basePath)}">&larr; Newest</a>`);
	if (page.olderHref !== null) links.push(`<a href="${escapeHtml(page.olderHref)}">Older &rarr;</a>`);

	const newest = page.events[0]?.key ?? '';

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
<main data-live="${page.isFirstPage ? '1' : '0'}" data-newest="${escapeHtml(newest)}" data-total="${page.total}">
<header>
<h1>Cat cam alerts</h1>
<span class="count">${page.total} stored</span>
</header>
${page.events.length === 0 ? '<p class="empty">No alerts yet.</p>' : `<div class="grid">\n${cards}\n</div>`}
${links.length === 0 ? '' : `<nav>${links.join('')}</nav>`}
</main>
<script>${page.isFirstPage ? LIVE_PAGE : LOCALIZE_TIMES}</script>
</body>
</html>
`;
}
