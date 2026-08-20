# cat-cam-history

Private alert-photo archive for cat-motion-watch. The Python watcher POSTs a
JPEG to `/ingest`; you browse them at `/h/<VIEW_TOKEN>`. R2 is the only store.
The newest page polls every four seconds and swaps in new alerts; older pages
do not.

This Worker is published only at `https://cat-cam-history.<subdomain>.workers.dev`.
Do not add `route`, `routes`, `zone_id` or `zone_name` to `wrangler.toml`. Do
not attach it to `spacedogs.com.au` (or any other real domain on the account).
`verify.sh` fails the build if a domain binding appears.

## Local

```
cp .dev.vars.example .dev.vars
npm install
./verify.sh
```

`.dev.vars` is gitignored. Production tokens are a different pair, set with
`wrangler secret put` — never `[vars]` in `wrangler.toml`, which would overwrite
the live secrets on the next deploy.

## Deploy

```
npx wrangler r2 bucket create cat-cam-alerts --location oc
npx wrangler deploy
printf '%s' "$(openssl rand -hex 32)" | npx wrangler secret put INGEST_TOKEN
printf '%s' "$(openssl rand -hex 32)" | npx wrangler secret put VIEW_TOKEN
```

Then set `HISTORY_URL` (the workers.dev origin) and `HISTORY_INGEST_TOKEN` (the
same ingest value) in the watcher's `.env`. Browse at:

```
https://cat-cam-history.<subdomain>.workers.dev/h/<VIEW_TOKEN>
```
