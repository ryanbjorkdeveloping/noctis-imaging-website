# Deploying to Cloudflare

Two halves on two origins:

| half | size | where | how it gets there |
|---|---|---|---|
| the site (HTML/CSS/JS) | ~3 MB | Cloudflare **Pages** | `git push`, auto-deploy |
| `ui/data/` | 3.4 GB / 112k files | Cloudflare **R2** | `./deploy/sync-data.sh --go` |

They are joined by exactly one string: `REMOTE` in `ui/data-base.js`.
Local dev is immune — that file forces the prefix empty on `localhost`, so
`./serve.sh` keeps working off disk no matter what `REMOTE` says.

---

## Stage 1 — data into R2

1. Cloudflare dashboard -> **R2** -> Create bucket -> `noctis-data`.
   Location: Automatic. No public access yet.
2. **R2 -> Manage API Tokens -> Create** -> *Object Read & Write*, scoped to
   this bucket. Save the Access Key ID, Secret, and the account-id endpoint
   `https://<account-id>.r2.cloudflarestorage.com`. The secret is shown once.
3. `brew install rclone && rclone config`
   ```
   n) New remote
   name>              r2
   Storage>           s3
   provider>          Cloudflare
   env_auth>          false
   access_key_id>     <from step 2>
   secret_access_key> <from step 2>
   region>            auto
   endpoint>          https://<account-id>.r2.cloudflarestorage.com
   ```
4. `./deploy/sync-data.sh`        <- dry run, confirm the file count
   `./deploy/sync-data.sh --go`   <- real. 3.4 GB; expect 30-90 min on a home
                                     connection. Resumable: re-run to continue.

## Stage 2 — expose the bucket

**Before you own a domain:** R2 bucket -> Settings -> **Public Development URL**
-> Enable. You get `https://pub-<hash>.r2.dev`. Rate-limited and meant for
development, which is fine for private staging.

**After you register noctisimaging.com:** R2 -> Settings -> **Custom Domain** ->
`data.noctisimaging.com`. Unmetered, CDN-cached, no rate limit. Swap `REMOTE`
in `data-base.js` to it and redeploy — that is the whole migration.

## Stage 3 — CORS (do NOT skip)

The site and the data are on **different origins**, so every fetch is
cross-origin. Without this the pages load and then silently show nothing.

Edit `deploy/r2-cors.json`, replace `REPLACE-ME.pages.dev` with your real Pages
subdomain, then R2 bucket -> **Settings -> CORS policy -> Edit** and paste it.

## Stage 4 — the site onto Pages

1. Push this repo to GitHub (private is fine).
2. **Commit `ui/vendor/aladin/aladin.js`.** It is currently gitignored, so a
   Pages deploy would ship without it and every Aladin page would break in
   production while working locally:
   ```
   git add -f ui/vendor/aladin/aladin.js
   ```
3. Cloudflare -> **Workers & Pages -> Create -> Connect to Git**.
   - Project name: `noctis-imaging-website` (must match "name" in wrangler.jsonc)
   - Build command: `bash deploy/build.sh`
   - Deploy command: *(leave empty -> defaults to `npx wrangler deploy`)*
   - Path: `/`

   The dashboard's current flow is Workers Builds, which deploys via
   `wrangler deploy` and so needs `wrangler.jsonc` at the repo root. That file
   declares a static-assets-only Worker pointing at ./dist -- no code runs.
4. Set `REMOTE` in `ui/data-base.js` to your `https://pub-<hash>.r2.dev/` URL,
   commit, push. Pages redeploys in ~30s.
5. Your site is at `https://<project>.pages.dev`.

## Stage 5 — make staging actually private

`*.pages.dev` is **unlisted, not private** — anyone with the link can read it.

Cloudflare **Zero Trust -> Access -> Applications -> Add -> Self-hosted**:
- Domain: your `<project>.pages.dev`
- Policy: *Allow*, include **Emails** -> `ryanbjork01@gmail.com`

Visitors then get a one-time-code email prompt. Free for up to 50 users.
Delete the Access app when you want to go public.

Note this gates the **site**, not the bucket. The r2.dev URL stays readable to
anyone who has it — it holds public ZTF-derived imagery, so that is a
disclosure question, not a security one. Tighten it after the domain move by
putting the custom domain behind a Cloudflare rule if you care.

## Stage 6 — the domain

Register `noctisimaging.com` (Cloudflare Registrar sells at cost). Then:
- Pages project -> Custom domains -> add `noctisimaging.com`
- R2 bucket -> Custom domain -> `data.noctisimaging.com`
- `REMOTE = "https://data.noctisimaging.com/"` in `data-base.js`, push
- Add both to `deploy/r2-cors.json` and re-save the CORS policy

---

## Rebuilding data later

`ui/data/` is generated. After a new harvest:
```
.venv/bin/python ui/build_survey.py --verify
.venv/bin/python ui/build_cell_stacks.py
.venv/bin/python ui/build_cell_fits.py
./deploy/sync-data.sh --go          # syncs only what changed
```
