# 0014 web hosting for the browser app

Status: proposed, awaiting the owner. Nothing here is set up: no deploy, no Pages, no Space, no workflow.

## Question

MIT-911: where should the static app (`web/dist`, about 2.8 MB including lazy assets, relative paths, no server)
live so a posted link opens the game with a preview card?

## What the app needs from a host

Static files with correct MIME types, HTTPS (clipboard, MediaRecorder and `DecompressionStream` need a secure
context), the `Content-Type` of `.gz` assets left alone (the loader copes with servers that add
`Content-Encoding: gzip`), a stable URL for `og:url` / `og:image`, and cheap redeploys. No backend, cookies or
analytics.

## Options

| | GitHub Pages (Actions deploy from this repo) | Hugging Face static Space | Vercel / Netlify |
| --- | --- | --- | --- |
| Cost | Free for public repos; private repos need a paid plan | Free | Free hobby tier, limits on bandwidth and commercial use |
| Custom domain | Yes, CNAME plus HTTPS | Yes, on paid Spaces only; otherwise `owner-name.hf.space` | Yes, free |
| CI fit | Native: one workflow builds `web/` and publishes; PR previews need extra setup | Push to a Space git repo or `huggingface_hub` upload from CI; the build artifact is committed or uploaded | Git integration builds on every push, PR previews built in |
| Fit with the HF leaderboard plan | Neutral; links to the Hub dataset and Space | Best: app, dataset and leaderboard share one org and audience | Neutral |
| Lock-in and risk | Low; plain static files | Low; the Space is just files | Low, but a third account and dashboard |
| Link-preview card | Works from `index.html` meta tags | Space pages wrap the app in an iframe; crawlers read the Space page's own card, not our meta tags, so the share link should be the direct `*.hf.space` URL | Works |

## Recommendation

GitHub Pages, deployed from this repo by an Actions workflow on tags or manual dispatch. It keeps the build, the
test run and the published files in one place with the least new surface (no new account, no token to a third
party), is free, supports a custom domain later, and serves our own Open Graph tags directly. Link the HF
leaderboard Space and dataset from the app footer instead of hosting the app there. Revisit if the repo stays
private (then a static HF Space is the free option) or if PR previews become important (then Netlify or Vercel).

## If approved, the steps (not done)

1. Pick the public URL; build with `SITE_URL=<url/> npm run build` so `og:url` and `og:image` are absolute
   (see `web/docs/app.md`). Optionally set `VITE_WATERMARK` so clips carry it.
2. Add a workflow that runs `npm test` and `npm run build` in `web/` and publishes `web/dist` with
   `actions/deploy-pages`; enable Pages (source: Actions) in the repo settings.
3. Check the card with the platform validators and open the link on Safari and a phone (untested so far).
