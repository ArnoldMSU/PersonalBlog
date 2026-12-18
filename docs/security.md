# Security

What protects the site, the call demo and the repository, and what to keep in mind when
changing them. Last full review: 2026-12-18.

## Site

- Static files behind Cloudflare: floods of page requests are absorbed by its network and
  static-asset requests are free and unmetered, so they cost nothing.
- Security headers for every page and file are in `public/_headers` (Content-Security-Policy,
  HSTS, no framing, no MIME sniffing, microphone only for this site).
- The policy allows scripts only as files from this site. `astro.config.mjs` stops Astro from
  inlining small scripts into the HTML; an inline `<script>` or `onclick=` would be blocked.
  A new third-party host (fonts, embeds, analytics) must be added to the policy; Cloudflare
  Web Analytics (static.cloudflareinsights.com, cloudflareinsights.com) already is.
- `npm audit` is clean; `overrides` in `package.json` pin patched KaTeX and css-what (both run
  only at build time). Dependabot opens weekly update PRs (`.github/dependabot.yml`).

## Call demo (`code/speech-compression/call/`)

- `/call/ws` and `/call/ice` answer only pages of this site (Origin / Sec-Fetch-Site check)
  and at most 60 requests a minute per IP address and endpoint (`ratelimits` in
  `wrangler.jsonc`).
- A room relays only offers, answers and ICE candidates, rebuilt field by field, so nobody can
  fake "joined", "left" or "welcome" messages. A socket that sends over 200 messages in
  10 seconds is closed; messages over 16 kB are dropped. Rooms hold at most six people.
- Audio packets come from other people's browsers: the codec worker accepts only the codecs and
  bitrates the page offers, at most 1275 bytes and 150 packets a second per person. The C
  decoders were fuzzed with AddressSanitizer on random packets of every codec and bitrate.
- TURN credentials (once configured) are short-lived and only handed out through the limited
  `/call/ice`.

## Repository

- Public; no secrets in history (gitleaks, 2026-12-17). The only secret is the Buttondown key
  in Actions, used only on pushes to `main`. Secret scanning and push protection are on.
- Workflow tokens are read-only (`permissions: contents: read`).
