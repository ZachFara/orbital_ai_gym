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
