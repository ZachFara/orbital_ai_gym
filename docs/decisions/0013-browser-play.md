# 0013 browser play: pygbag works as a demo, a TS port is the product

## Question

MIT-908: can the existing Python (numpy physics, pygame renderer, gymnasium)
run in a browser through pygbag (pygame-ce compiled to WebAssembly), so people
can play from a link and watch the trained AI land? Or do we port to
JavaScript/TypeScript?

## What I tried

pygbag 0.9.3 (CPython 3.12 wasm, pygame-ce 2.5.7, numpy 2.0.2 from pygbag's own
wheel index). Docs checked: the pygbag README and wiki (the Context7 index has no
pygbag entry). From them: the app folder needs a `main.py` with an
`async def main()` that does `await asyncio.sleep(0)` each frame, ending in
`asyncio.run(main())`; only pygame-ce is supported; numpy is a prebuilt wheel pulled
in by a PEP 723 header or by import scanning; `pygbag <folder>` builds and serves on
`localhost:8000`, `--build` only builds.

`web/spike/main.py` is `fly_manual.py` as an async loop: keyboard flight, warp, stage,
reset, `m` switches between `TwoStageToOrbit-v0` and `ToMoon-v1`, both through
`gym.make`, using the existing `Renderer` in human mode unchanged.
`web/build.sh` stages it with `orbital_gym` and gymnasium (pure Python, `--no-deps`
install into a temp dir, zipped to `libs.zip`) and runs pygbag. No orbital_gym code
was changed.

Problems met, in order:

1. pygbag scans every `.py` for imports and tries PyPI for what it does not know.
   Gymnasium's optional imports make it stall (blank grey page, no error). Shipping the
   dependencies as a zip on `sys.path` avoids the scanner.
2. Gymnasium's `vector` package imports `_multiprocessing`,
   `multiprocessing.sharedctypes` and `multiprocessing.synchronize`, which do not exist
   in the wasm build. The import stalls on a PyPI 404, silently. Stubbing the three in
   `sys.modules` before `import gymnasium` fixes it (we never use vector envs).
3. Debugging is poor: Python errors do not reach the console unless the app catches
   them and calls `platform.window.console.log`.

After that it ran: orbital_gym registered, `gym.make` worked, the HUD, zoom buttons
and rocket rendered, keyboard input and both missions worked.

## Measurements

Chrome on an Apple-silicon Mac, localhost, 2.2x device pixel ratio, one run each.

| What | Result |
| --- | --- |
| Frame rate, TwoStageToOrbit-v0, warp x1 | 19-21 fps (target 30; `clock.tick(30)` never binds) |
| Frame rate, ToMoon-v1, warp x1 | 20-22 fps |
| Frame rate, ToMoon-v1, warp x20 | 19-20 fps (the physics is cheap, drawing is the cost) |
| Console errors | none after the two stubs above |
| First load on a cold browser cache | about 19 s until numpy and pygame were in (localhost) |
| Reload, warm cache | under 8 s from navigation to a drawn frame |
| Imports plus `make` plus first frame | 0.1 s once the runtime is up |
| Download | about 36 MB raw: wasm 13.4, numpy wheel 12.5, runtime data 6.7, pygame-ce 1.5, runtime js 0.9, our code 0.6 |

No CDN compression was measured (localhost server sends raw), so a hosted size would
be smaller, perhaps half. Mobile was not tested; pygbag's docs say iOS 15+ and a
touch-to-start gate (the page needs a click before Python runs).

## Verdict

- **Go for pygbag as a quick shareable demo.** It runs the unmodified env and renderer
  with about 60 lines of glue. It is the cheapest way to get a playable link.
- **No-go as the product.** Rendering sat near 20 fps (not tuned; the cost is the
  unchanged software `pygame.draw` path in wasm); a 36 MB first load; a
  click-to-start screen and a console-less terminal canvas; and the gymnasium stubs are
  a fragile fix that breaks on the next gymnasium upgrade. It also needs pygbag's CDN
  at runtime unless we self-host the runtime files.
- **Marginal for MIT-910 (watch the AI land).** Playback needs the policy, which
  cannot run through torch here (see below), so it relies on the numpy export anyway.

Recommendation: if the owner wants a link this week, hold the pygbag build as the demo
and say so. For the public playable page build the TS port below. Hosting is out of
scope here and needs the owner's OK.

## TS port outline (if we go)

- Size: the physics is `bodies.py`, `guidance.py`, `kinematics.py`, `presets.py`,
  `touchdown.py` and the four missions, about 2,200 lines of mostly scalar math. The
  Renderer (789 lines) maps almost one to one to canvas 2D (`arc`, `fillRect`,
  `lineTo`); it has no pygame-specific behaviour beyond `Surface` blits and fonts.
- Physics: mirror `Simulation` and the mission `step` functions in TS with `number` and
  `Float64Array`. Keep Python as the reference; do not edit it to suit the port. The
  sim uses 0.1 s substeps, so float64 results should match to a small tolerance.
- Parity test: once MIT-893 lands `tests/golden`, replay the same action sequences in
  TS (vitest) and compare per-step observations, reward, `info` and termination to the
  golden trajectories (tolerance about 1e-9 relative for short runs, looser for long
  ones; assert exact termination step). Add one test per mission and per preset
  (`TwoStageToOrbit-v0`, `ToMoon-v1`, `ToMars-v0`).
- Renderer: canvas 2D, requestAnimationFrame at 60 fps with the sim stepped at
  1 s per step x warp; same camera, HUD and zoom logic; keyboard and touch controls.
- Repo: `web/` as a separate package (own `package.json`), no import from Python, data
  shared only through JSON (presets, golden files).
- Cost guess: physics plus parity tests 2-3 days, renderer 1-2 days.

## What MIT-910 (trained policy in the browser) needs

Torch cannot run in the browser build. Export the actor MLP from the SB3 checkpoint
(the `mlp_extractor.policy_net.*` and `action_net.*` weights, plus the observation
normalisation if any) to JSON or `.npz`. Inference is then two or three matmuls with a
tanh: about 20 lines of numpy (for the pygbag demo) or a plain TS function. Parity test:
the exported net must reproduce the torch actions on a few thousand recorded
observations to about 1e-5. Deterministic actions only (no sampling), and the same
observation builder has to exist in the TS port.
