# The web app (MIT-909)

`npm run dev` serves it; `npm run build` writes a static site to `web/dist` (relative paths, host anywhere;
`npm run build:lib` builds the library as before). Nothing is deployed by the repo (MIT-911).

- `src/app/main.ts` start screen, in-run bar, touch controls, end card, Share. `?touch` forces the touch layout, `?dev` adds a mission picker.
- `src/app/session.ts` one run: env, who flies (keyboard/touch, recorded autopilot, trained policy, or a shared log), action log.
- `src/app/state.ts` URL hash `#env=..&seed=..&mode=fly|auto|ai[&site=..][&log=..]`. `log` is the Fly action log
  (int8 rows, run-length coded, deflate, base64url); Share leaves it out when the hash would pass 6000 chars (start-only).
- `src/app/catalog.ts` mission cards.

Modes: Fly; Watch autopilot (the recorded Python pilot, `tests/golden/replays`, non-practice missions); Watch AI
(trained policy from `data/policy_moon_v*.bin.gz`, practice moon landings, any seed; the site comes from the seed).

Replays, start banks and policies are lazy `import.meta.glob` assets: only the chosen mission's files are fetched.
Not tested: Safari, a real phone.

## Sharing media (MIT-911)

- **Save clip** (end card, every mode): replays the finished run offscreen at 576x324 (the compact HUD layout, which needs under 640 px wide) or 720x720 and records about
  15 s with `MediaRecorder` (MP4 where the browser offers it, else WebM). A survey pass (`src/app/schedule.ts`) gives
  launch, staging, thrust, low passes and the last seconds real-time-ish frames and flies through coasts. A title card
  opens the clip and the outcome card closes it. `VITE_WATERMARK` (build time, default empty) adds a small corner text.
  A Fly run replays its own action log, so the clip is the exact flight. No GIF: a dependency-free encoder is
  possible but 15 s at this size would be several MB, so video is the format.
- **Link previews**: `index.html` has Open Graph and Twitter card tags. Build with `SITE_URL=https://host/path/`
  (trailing slash) to make `og:url` and `og:image` absolute; with it empty (the default) `og:url` is dropped and
  `og:image` is the relative `preview.png`. `public/preview.png` (1200x630) is made from a real frame by
  `scripts/make_preview.sh` (headless Chrome on `/?preview`); rerun it when the look changes.
- Hosting proposal: `docs/decisions/0014-web-hosting.md` (awaiting the owner).
