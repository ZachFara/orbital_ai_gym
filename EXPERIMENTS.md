# Moon-landing experiment log

Every attempt is an MLflow run in `mlflow.db` (experiment `moon-landing`);
`python scripts/explog.py` prints the table, `mlflow ui --backend-store-uri
sqlite:///mlflow.db` opens the dashboard. This file mirrors each finished run as a
short entry: hypothesis, outcome, diagnosis. Newest at the bottom.

## Prior attempts (before this log existed, reconstructed from the code)

- **train_ppo.py / train_guided.py (PPO, BC + JSRL prefix).** Reached orbit;
  on the moon mission the policy exploited the duration reward by loitering
  (fixed in the env), then a BC clone of the direct-descent autopilot arrived
  at ~450 m/s: the autopilot rides the suicide-burn boundary with no margin,
  so the landing is unlearnable by imitation plus small-noise exploration.
- **train_her.py (TD3+BC + HER, residual, orbit-first).** Documents a long
  chain of fixes: critic collapse, BC anchor drift, escape exploit when only
  crashes were penalised, dense per-step level reward wrecking landings, a
  60:1 reward-scale ratio. The orbit-first setup (park in low moon orbit, then
  learn deorbit + descent with hover-relative throttle) was reached but no
  trained model survives (models/ is empty after the machine reorganisation),
  so its result is unknown.

## Baseline measurements (2026-11-10)

| flight | end | rel speed | miss | dv used | steps |
|---|---|---|---|---|---|
| direct autopilot | landed_moon | 8.7 m/s | 285 km | 6523 m/s | 2956 |
| direct + divert | landed_moon | 16.7 m/s | 301 km | 8170 m/s | 2675 |
| orbit-first, site 0 / 90 / 180 / -90 deg | landed_moon_site x4 | ~1 m/s | 6-7 km | ~8400 m/s | 5200-6200 |

The orbit-first autopilot solves the whole mission for any site. The RL task
worth posing is therefore the segment after parking-orbit entry: when to
deorbit and how to fly the powered descent to a random site. The env steps at
~18k steps/s per process.

## 2026-11-10 23:11 - smoke  (`966dbf53`, FINISHED)

**Hypothesis:** smoke test of the pipeline

**Outcome:** level reached 0.00; final on-site 0%, soft 0%, crash 0%, median miss 3065.9 km, 61,440 steps in 0 min

**Diagnosis:** (fill in with `mlflow` tag edit or explog) see curriculum level history: 

**Key metrics:** final/level=0, final/on_site=0, final/soft=0, final/crash=0, final/timeout=1, final/miss_km_med=3.07e+03, final/rel_med=2.33e+03, final/dv_mean=3.94e+03, final/native=-471, final/full_mission=2.01e+03

## 2026-11-10 23:25 - ppo-curriculum-v1  (`b782a9be`, KILLED)

**Hypothesis:** PPO from scratch with a reachable-state curriculum (expert states, ttl-capped by level), moon-frame actions, hover throttle, difference-form shaping on site distance + speed, terminal +10 on-site / graded crash. Expect the curriculum to climb from touchdown to full descent; the open question is whether deorbit timing (level > 0.5) is learnable by pure RL.

**Outcome:** killed at ~1M steps: curriculum never left level 0 (on-site rate flat at 55-65%, crash 10-18%, episodes 3-4 steps). Throughput 7.4k steps/s with 8 envs.

**Diagnosis:** the level-0 start states are the expert's last ~15 steps, but the expert itself touches down 6-8.5 km from the commanded site (site radius 8 km; two of 24 sites it misses outright), so a large share of level-0 episodes are off-site before the policy acts and the 80% on-site threshold is unreachable by construction. Fix: center the site on the expert's ACTUAL touchdown bearing for descent-phase start states (site noise then grows with level).

## 2026-11-10 23:50 - ppo-curriculum-v2  (`f01fd90d`, KILLED)

**Hypothesis:** v1 with the bank fix: descent-phase start states aim at the expert's actual touchdown bearing (site noise grows with level), so level 0 is achievable. Same PPO + reachable-state curriculum.

**Outcome:** killed at ~4.5M steps: passed level 0 immediately, then stuck at level 0.05 (ttl<=24) with on-site 60-69%, crash 30-40%; policy std only fell 0.34 -> 0.33

**Diagnosis:** two things. (1) The env's hover_control throttle is hover*exp(3*a0): PPO's exploration std 0.33 on a0 is +-1 g of random vertical acceleration per second, so stochastic rollouts near the ground crash regardless of the mean policy, and the deterministic policy learned to hover-oscillate at 0-15 m rather than commit (traces: alt bouncing 0.2 -> 12 m for hundreds of steps, eventual 40-95 m/s impact). (2) A quarter of the expert's ttl<=20 states are still 0.5-1 km up falling at 150-190 m/s (its descent is a vertical dive with a last-second suicide burn), which need immediate full throttle; those are legitimately hard but learnable. Fix for (1): a gentler throttle map (linear below hover, quadratic above) and smaller/smoother exploration (log_std_init -2, optionally gSDE).

## 2026-11-10 23:22 - abl-exp-std1  (`53d3c225`, FINISHED)

**Hypothesis:** ablation @ fixed level 0.1: env's exp throttle, std 0.37 (the v2 setting) - control

**Outcome:** level reached 0.10; final on-site 3%, soft 16%, crash 84%, median miss 206.0 km, 1,507,328 steps in 3 min

**Diagnosis:** (fill in with `mlflow` tag edit or explog) see curriculum level history: 

**Key metrics:** final/level=0.1, final/on_site=0.0312, final/soft=0.156, final/crash=0.844, final/timeout=0, final/miss_km_med=206, final/rel_med=219, final/dv_mean=3.43e+03, final/native=-29.7, final/full_mission=2.45e+03

## 2026-11-10 23:25 - abl-lin-std1  (`3b289efa`, FINISHED)

**Hypothesis:** ablation @ fixed level 0.1: linear/quadratic throttle map, std 0.37

**Outcome:** level reached 0.10; final on-site 0%, soft 0%, crash 100%, median miss 213.8 km, 1,507,328 steps in 3 min

**Diagnosis:** (fill in with `mlflow` tag edit or explog) see curriculum level history: 

**Key metrics:** final/level=0.1, final/on_site=0, final/soft=0, final/crash=1, final/timeout=0, final/miss_km_med=214, final/rel_med=1.47e+03, final/dv_mean=3.39e+03, final/native=-92.9, final/full_mission=2.39e+03

## 2026-11-10 23:29 - abl-lin-std2  (`c54a63c9`, FINISHED)

**Hypothesis:** ablation @ fixed level 0.1: lin throttle map, std 0.135

**Outcome:** level reached 0.10; final on-site 0%, soft 0%, crash 0%, median miss 845.0 km, 1,507,328 steps in 3 min

**Diagnosis:** (fill in with `mlflow` tag edit or explog) see curriculum level history: 

**Key metrics:** final/level=0.1, final/on_site=0, final/soft=0, final/crash=0, final/timeout=0, final/miss_km_med=845, final/rel_med=3.23e+03, final/dv_mean=3.94e+03, final/native=-105, final/full_mission=2.37e+03

## 2026-11-10 23:32 - abl-lin-sde  (`9257aa6d`, FINISHED)

**Hypothesis:** ablation @ fixed level 0.1: lin throttle map, gSDE (smooth exploration, resampled every 8 steps)

**Outcome:** level reached 0.10; final on-site 0%, soft 0%, crash 0%, median miss 269.9 km, 1,507,328 steps in 3 min

**Diagnosis:** (fill in with `mlflow` tag edit or explog) see curriculum level history: 

**Key metrics:** final/level=0.1, final/on_site=0, final/soft=0, final/crash=0, final/timeout=1, final/miss_km_med=270, final/rel_med=1.06e+03, final/dv_mean=0, final/native=-3.81, final/full_mission=2.48e+03

## Ablation 1 (fixed curriculum level 0.1, 1.5M steps each): throttle map x exploration

| run | throttle | log_std_init | on-site (train, end) | crash |
|---|---|---|---|---|
| abl-exp-std1 | env exp (K=3) | -1.0 | **92%** | 6% |
| abl-lin-std1 | lin/quad | -1.0 | 81% | 12% |
| abl-lin-std2 | lin/quad | -2.0 | 62% | 29% |
| abl-lin-sde | lin/quad | -1.5 + gSDE/8 | 1% | 79% |

Reading: the v2 diagnosis (exponential throttle gain too sensitive to PPO
noise) was wrong, or at least not the binding constraint. Larger exploration
noise learns faster here; gSDE's slowly varying noise just produces long
dithering episodes. The v2 stall at level 0.05 remains unexplained by this
ablation; v3 simply starts the curriculum at level 0.1 with the control
settings. Note the automatic "final" eval in these four runs is the
from-orbit eval and is meaningless at level 0.1.

## Guidance channels validated (2026-11-11)

`conic_impact()` in `orbital_gym/rl/landing.py` predicts, from the
moon-relative state alone, whether the coasting path reaches the surface,
when, and at what speed (radial/tangential). Checked against brute-force
engine-off coasting in the simulator across bank states from 5 to 400 steps
before touchdown: time to impact within one step, impact speed within ~1%
(the residual is the planet's tide over long coasts). The expert's own
dive states have a full-thrust stop ratio of only 0.13-0.41, i.e. the
"knife-edge" landing was a controller property, not a physics one.

## 2026-11-11 - ppo-curriculum-v3  (`1a8460fc`, KILLED as baseline)

**Hypothesis:** full curriculum with the ablation-1 winner (env exp throttle, log_std -1), starting at level 0.1 (skipping the level 0-0.05 states where v1/v2 stalled). Expect levels to advance every ~1-2M steps; watch whether progress stalls where the expert's dive states (ttl 30-120) or the deorbit-timing states (level > 0.5) enter.

**Outcome:** stopped at 9.6M steps as the baseline for v4. Curriculum: 8k:0.10, 1040k:0.15, 1302k:0.20, 1785k:0.25, 2220k:0.30, 2768k:0.35, 3522k:0.40, 6848k:0.45, 9797k:0.50. Soft-landing rate 95-99% from level 0.3 on (the knife-edge touchdown is learned), but on-site rate plateaued at 60-71% at levels 0.4-0.45 for 6M steps; from-orbit eval never left the parking orbit (0% soft).

**Diagnosis:** lateral site precision is the bottleneck for the base observation: mean miss 6.4-6.9 km against an 8 km radius once the site offset noise reaches ~8 km (level 0.4). The base obs encodes the predicted miss only as sin/cos of a ~0.05 rad angle, a weak signal. v4 (same settings + zero-effort guidance channels incl. signed miss on an asinh scale) cleared level 0.4 in 0.29M steps vs 3.3M here.

## 2026-11-11 - ppo-zem-v4  (`868ee8a7`, KILLED to fold in fixes)

**Hypothesis:** v3 settings plus 8 zero-effort guidance channels in the observation (ballistic impact speed and its radial/tangential split, time to impact along the conic, signed predicted miss on an asinh scale, stop ratio at full thrust, braking delta-v vs remaining, reaches-surface flag). Expect faster curriculum progress and better site precision than v3 (which plateaued at level 0.4, 69% on-site), since site targeting becomes nulling a gauge. 4 envs x 2048 steps, in parallel with v3.

**Outcome:** stopped at 3.6M steps to fold in two fixes. Curriculum: 8k:0.10, 1572k:0.15, 1687k:0.20, 1916k:0.25, 2244k:0.30, 2301k:0.35, 2359k:0.40, 2646k:0.45 -- cleared level 0.4 in 0.29M steps where v3 needed 3.3M, confirming the guidance channels. At 0.45 for 1M steps: deterministic on-site 74% / soft 97%; stochastic 62% / 90% (the gate reads the stochastic number).

**Diagnosis:** breakdown by initial offset between site and ballistic impact point: 0-4 km offset -> 64% on-site, median miss 7 km; 12-18 km offset -> 91%, miss 1.3 km. The policy applies a learned prior about where the site usually sits relative to the expert's trajectory instead of nulling the miss gauge. Cause: the only lateral gradient is the 3D site-distance potential, which is dominated by altitude during a descent. v5 adds a potential on the predicted miss itself and gates level advances on a 48-episode deterministic probe.

## 2026-11-11 - ppo-zem-v5  (`a8f09e6c`, KILLED to fold in fixes)

**Hypothesis:** v4 (guidance channels) plus (a) a potential-based shaping term on the predicted zero-effort miss (w=2, 20 km scale, capped 200 km) so lateral error has gradient throughout the descent, and (b) level advances gated on a 48-episode deterministic probe at the current level instead of the noisy rollouts. Expect the site-precision plateau at 0.4-0.45 to clear and the from-orbit eval to show on-site landings once level > 0.6.

**Outcome:** stopped at 2.7M steps, just after reaching level 0.5. Curriculum: 8k:0.10, 786k:0.15, 1310k:0.20, 1466k:0.25, 1597k:0.30, 1613k:0.35, 1679k:0.40, 1703k:0.45, 2678k:0.50 -- level 0.4 cleared in 25k steps (v4 0.29M, v3 3.3M); ~1M steps at 0.45. Deterministic @0.45: on-site 61%, soft 99%, crash 0.5%. The per-rollout 48-episode probe halved throughput (4.1k fps vs 7.5k).

**Diagnosis:** the 0.45 wall is a curriculum artifact: for post-deorbit starts the expert touches down 13-48 km upstream of the ballistic impact point, and the site noise (sigma 0.12*level rad, 19 km at level 1) sometimes puts the site at or beyond that point. Upstream sites: 81-94% on-site; at/beyond: 0-9%, since reaching them means staying aloft longer, which the real from-orbit task never needs (there the policy picks the deorbit time). Also the policy spends 1.2-2.1 km/s per episode (hover detours; expert ~1.1). v6: cap descent-start site sigma at 0.04 rad, probe every 3rd rollout, fuel cost 0.0005/(m/s).

## 2026-11-11 - ppo-zem-v6  (`c1b68c0b`, KILLED to fold in fixes)

**Hypothesis:** v5 plus: descent-start site offset noise capped at 0.04 rad (6.4 km) so every curriculum start is reachable by braking (v5 showed sites beyond the ballistic impact point are a different, unneeded manoeuvre); deterministic probe only every 3rd rollout (throughput); fuel cost 0.0005 per m/s to discourage 2 km/s hover detours. Expect the curriculum to pass 0.5 and the from-orbit eval to show on-site landings as orbit-coast states enter (level > 0.5).

**Outcome:** stopped at 3.6M steps. Curriculum: 8k:0.10, 368k:0.15, 958k:0.20, 983k:0.25, 1228k:0.30, 1400k:0.35, 1622k:0.40, 1646k:0.45, 1695k:0.50 -- reached level 0.5 (full descent incl. the deorbit burn) at 1.7M steps, the fastest yet; then 1.9M steps at 0.5 with on-site 45-64%, soft 71-81%, crash 12-17%, timeout 8-13%, probe ~0.5-0.6, no clear trend.

**Diagnosis:** the new states at 0.5 start in orbit just before the expert's deorbit, and the expert's 'deorbit' is a full retro burn (ecc 0.02 -> 1.0 in 20 s: stop, drop, brake). Two signal problems there: (1) while the coasting path misses the moon, the predicted-miss channel and potential point at the periapsis of a near-circular orbit, i.e. +-320-460 km with sign flips; (2) the miss potential was linear with a 200 km cap, so the orbit->touchdown swing was 20 units against +10 for landing on-site and ~2 for the last 20 km. v7: asinh-shaped miss potential held constant (worst case) while not reaching the surface, and the obs channel reports the along-track site offset from the sub-point in orbit.

## 2026-11-11 - ppo-zem-v7  (`e1d2caa0`, KILLED to fold in fixes)

**Hypothesis:** v6 plus: miss potential asinh-shaped (orbit->touchdown swing ~1.7w, last 20 km ~0.7w instead of 20:2) and held constant while the coasting path does not reach the surface (no periapsis garbage, no reward dip when the retro burn starts); the obs miss channel reports the along-track site offset from the sub-point while in orbit. Expect level 0.5 (deorbit burn) to clear and the from-orbit eval to produce on-site landings as coast states enter.

**Outcome:** stopped at 2.6M steps. Curriculum: 8k:0.10, 466k:0.15, 1155k:0.20, 1302k:0.25, 1376k:0.30, 1671k:0.35, 1695k:0.40, 1744k:0.45, 1769k:0.50 -- same wall at 0.5 as v6 (on-site 49-59%, soft 76-79%, timeout 12%). First ever from-orbit on-site landing in a periodic eval (6% at 1M), not sustained.

**Diagnosis:** deterministic breakdown at 0.5: starts inside the descent land on-site 70-75%; starts in orbit before the retro burn (ttl 205-222) time out 44/59 with ZERO thrust, and the few self-initiated deorbits land 100-350 km off. The shaping reshape was not the binding constraint: with gamma 0.995 a +10 landing ~1000 steps away is worth 0.07 now, so waiting for the right phase has no value and a 25 s blind retro burn is never discovered; the timeout penalty 600 steps out is worth 0.5. v8: gamma 0.9995 (half-value horizon ~1400 steps = one lunar orbit), gae-lambda 0.98, and the curriculum spreads the retro burn + the 40 s before it over levels 0.5-0.65 instead of one jump.

## 2026-11-11 - ppo-zem-v8  (`d8c9c331`, KILLED to fold in fixes)

**Hypothesis:** v7 plus gamma 0.9995 (was 0.995) and gae-lambda 0.98, so a landing up to one lunar orbit (~1400 steps) away keeps half its value and waiting for the right deorbit phase is worth something; curriculum levels 0.5-0.65 now cover the retro burn and the 40 s of coast before it in three steps. Expect the policy to start committing to deorbits from orbit states and the from-orbit eval to climb.

**Outcome:** stopped at 3.6M steps. Curriculum: 8k:0.10, 417k:0.15, 1302k:0.20, 1400k:0.25, 1646k:0.30, 2310k:0.35, 2383k:0.40, 2408k:0.45, 2506k:0.50, 2703k:0.55 -- first run past level 0.5 (in 200k steps), then 1M steps at 0.55 with on-site ~58%, probe 0.48-0.69, timeouts creeping 5% -> 10%, mean miss 29 -> 49 km.

**Diagnosis:** deterministic breakdown at 0.55: descent starts fine (ttl<192: 70-80% on-site). Orbit starts with the site in the lead window: the policy DOES deorbit now (gamma fix worked) but 150-340 steps late, lands 100-250 km off or burns 2.2-3.7 km/s and crashes dry. Orbit starts with a re-randomised far site: waits correctly, then hits MY episode cap (ttl+400 = ~610 steps) while the site needs up to ~1300 steps to come round -> guaranteed -10, i.e. the curriculum punished waiting. Also only ~7% of episodes at 0.55 started in the burn-commit states (sampler band 60-100% of the cap). v9: orbit starts get the full 1800-step window; sampler puts half the starts in the newest 15% of the range; probe 24 episodes every 5 rollouts.

## 2026-11-11 - ppo-zem-v9  (`6cd24c89`, KILLED to fold in fixes)

**Hypothesis:** v8 plus: orbit-coast starts (re-randomised site) get the full 1800-step window instead of ttl+400, so waiting up to a full orbit for the right phase is possible and not punished; the start sampler puts half of the episodes in the newest 15% of the time range (the burn-commit states were ~7% of episodes at 0.55); probe 24 episodes every 5 rollouts. Expect the deorbit timing to be learnable now and the from-orbit eval to climb once the level passes ~0.65.

**Outcome:** stopped at 2.7M steps. Curriculum: 8k:0.10, 409k:0.15, 1597k:0.20, 1679k:0.25 -- stalled twice (1.1M steps at 0.15, 0.9M at 0.25) with the stochastic on-site rate at 80-95% but the deterministic probe at 4-29%.

**Diagnosis:** not a v9-specific bug: traced the mean vs the sampled policy from the same start. The mean policy flies a clean braking descent, reaches 4 m at 2.5 m/s, then HOVERS at 2-5 m for 30-150 s translating sideways to shave a 3 km miss that is already inside the 8 km site radius (sampled policy: touches down ~30 s earlier). With gamma 0.9995 a hover step costs 0.05% of the landing bonus, so surface perfectionism is ~free, and the hover is fragile (earlier probes: 130-240-step episodes ending 10-16 km off). v10 adds a 0.02/step cost below 500 m altitude.

## Orbit-phase zero-effort miss (2026-11-11)

`MoonLandingEnv._zem()` now defines the predicted miss in every regime: the
conic impact point against where the site will be at impact (the moon is
tidally locked; the env's predictor ignores the 81 m/s site motion, a
16 km bias early in a fall), or, while the path does not reach the surface,
the touchdown of a stop-and-drop started now (burn drift at 0.9 a_max plus
site motion over burn + 1.2 x free-fall time), blended by horizontal speed.
Along the expert's flights it reads 3.6-5.3 km at the step the autopilot
fires its deorbit burn, stays continuous through the burn, and converges to
the true 7 km miss at touchdown. Used by v11 as both observation and
potential.

## 2026-11-11 - ppo-zem-v10  (`87e0228c`, KILLED as control)

**Hypothesis:** v9 plus a 0.02/step cost while below 500 m altitude, so that with gamma 0.9995 the mean policy commits to touchdown instead of hovering at the surface (v9: mean policy hovered 30-150 s at 2-5 m, probe gate stuck at 4-29% while sampled rollouts were 80-95%). Everything else as v9 (full window for orbit starts, newest-15% start sampler).

**Outcome:** stopped at 7.6M steps as the control for v11. Curriculum: 8k:0.10, 573k:0.15, 1392k:0.20, 1556k:0.25, 1597k:0.30, 2088k:0.35, 2334k:0.40, 2662k:0.45, 2703k:0.50, 2990k:0.55, 5120k:0.60. First run to clear 0.55 (at 5.1M); then 2.5M steps at 0.6 with on-site 45-48%, probe 33%, mean miss 70 km. From-orbit eval on-site/soft by step: 0M:0%/0%, 1M:0%/0%, 1M:0%/31%, 2M:0%/0%, 2M:0%/0%, 3M:0%/0%, 3M:0%/0%, 4M:0%/62%, 4M:6%/31%, 5M:0%/44%, 5M:0%/38%, 6M:6%/62%, 6M:0%/88%, 7M:0%/75%, 7M:12%/69% -- deorbits reliably (69-88% soft) but lands 150-200 km off: no timing.

**Diagnosis:** the hover cost fixed the probe gate (levels 0.1-0.5 in 2.7M steps, no deterministic/stochastic gap), and the orbit-start window fix removed the timeouts. What remains is deorbit timing, which here is learned only from the terminal reward difference (+10 on-site vs +1..5 off) hundreds of steps after the decision; that is slow and plateaus. v11 (same run + the stop-and-drop zero-effort miss in orbit) had half the mean miss at level 0.5 and is the continuation.

## 2026-11-11 01:29 - smoke2  (`3512510d`, FINISHED)

**Hypothesis:** smoke test of BoundedPPO

**Outcome:** level reached 0.05; final on-site 0%, soft 0%, crash 0%, median miss 2377.0 km, 20,480 steps in 0 min

**Diagnosis:** (fill in with `mlflow` tag edit or explog) see curriculum level history: 7k:0.05

**Key metrics:** final/level=0.05, final/on_site=0, final/soft=0, final/crash=0, final/timeout=0, final/miss_km_med=2.38e+03, final/rel_med=2.54e+03, final/dv_mean=3.94e+03, final/native=-355, final/full_mission=2.13e+03

## 2026-11-11 - ppo-zem-v11  (`0cc420ca`, KILLED to fold in fixes)

**Hypothesis:** v10 plus the zero-effort miss extended to the orbit phase: while the coasting path misses the moon, the gauge (obs channel and potential) is the touchdown of a standard stop-and-drop started now (burn drift + site motion during the fall), blended with the ballistic impact point by horizontal speed. Along the expert's flight it reads 3.6 km at the exact step the autopilot deorbits, with no tuning. Expect the deorbit timing to be learned from a dense gradient instead of the terminal reward alone; v10 continues in parallel as the control.

**Outcome:** stopped at 6.2M steps. Curriculum: 8k:0.10, 409k:0.15, 1228k:0.20, 1392k:0.25, 1433k:0.30, 1474k:0.35, 1515k:0.40, 1556k:0.45, 1679k:0.50, 2621k:0.55 -- fastest to 0.55 (2.6M vs v10's 5.1M; at 0.5 half of v10's mean miss), then collapsed at 0.55: on-site 25-34%, soft 55-59%, crash 25-32%, timeout 12-16%. First from-orbit eval at 500k already showed 12% on-site / 50% soft with a 27 km median miss (never seen before), not sustained.

**Diagnosis:** traced from a pre-deorbit state: the expert's burn scores +10.2 shaped return, the policy coasts with throttle pinned at -1.00 and times out at -8.2, so the reward is right and the policy cannot act on it. Policy mean for the throttle at the burn states is -2.1 with std 0.08 (started 0.37): 13 sigma from the engine-on threshold, so no sampled action ever fires the engine and the policy gradient toward burning is zero -- a saturation trap of an unbounded Gaussian mean with 'off' at the action boundary. It also stops mid-burn when handed mid-burn states. v12: BoundedPPO (penalty on |mean| > 1, std floor 0.2), everything else as v11.

## 2026-11-11 - ppo-zem-v12  (`b495d5a4`, KILLED to fold in fixes)

**Hypothesis:** v11 (orbit-phase ZEM gauge) trained with BoundedPPO: a penalty on the Gaussian mean outside [-1,1] and an exploration-std floor of 0.2, so 'engine off' can never become an absorbing state at the deorbit (v11: mean throttle -2.1, std 0.08 at the burn states, zero chance of ever firing). Expect the burn commit to be discoverable and the from-orbit on-site rate to climb past level 0.55.

**Outcome:** stopped at 4.7M steps. Curriculum: 8k:0.10, 409k:0.15, 983k:0.20, 1433k:0.25, 1515k:0.30, 1638k:0.35, 1720k:0.40, 1761k:0.45, 2170k:0.50, 3235k:0.55, 5406k:0.60 -- no collapse at 0.55 this time (bound loss stayed 0, std at the 0.2 floor) but a plateau like v10: on-site 38-50%, soft 79%, crash 17-20%, mean miss 40-49 km. From-orbit eval 6% on-site / 44% soft.

**Diagnosis:** new local optimum: the policy never fires a real retro burn; its throttle idles near hover (exp map: a0~-0.5..0 is 0.2-1x hover thrust, not off), so it spirals down on a trickle for 300-800 steps spending 2-3 km/s and lands 15-300 km off (expert-site orbit starts: median |gauge| seen before 'burning' 0.6 km -- the window passes and it does not commit; 72/103 land off-site). Bounding the mean removed the engine-off trap but a full burn is still ~1.7 action units from idle, a valley a unimodal Gaussian does not cross from reward alone. v13 anchors the policy to the fixed expert bank with a BC term inside PPO (coef 0.2) plus a BC warm start, keeping bounds, std floor and the ZEM gauge.

## Milestone: first learned full-mission landings (2026-11-11, v13 @ 4M steps)

`scripts/fly_moon_policy.py` with v13's best checkpoint, flown from the
launch pad (scripted prefix to the parking orbit, then the policy) on 16
sites: 6/16 `landed_moon_site` (0.3-7 km miss, 4-20 m/s, mission return
3040-3090 = the autopilot's), 7/16 soft but 15-64 km off, 3/16 crashed.
Pattern: sites that need a short wait after orbit entry land on target;
sites that need the longest wait (near 0 deg) get an early deorbit, a long
fuel-burning correction and a dry-tank crash. Consistent with the curriculum
being at level 0.6, where starts are at most ~17 s of coast before the
burn: long waits are not trained yet.

## Milestone: 79% on-site, 100% soft, full mission from the pad (2026-11-11, v13 @ 5M steps)

Checkpoint `models/ppo-zem-v13/best_5M_79pct.zip` (from-orbit eval: 81%
on-site, 100% soft, median miss 4.7 km). Full mission from the launch pad on
24 sites (`scripts/fly_moon_policy.py`): 19/24 `landed_moon_site` at 0.4-10.6
m/s and 0.7-7.6 km from the site, mission returns 3037-3090 (the autopilot
scores 3040-3090); 5/24 soft but off-site (sites -45..+15 deg, the ones that
need the longest wait in orbit: the policy deorbits 170-330 s after orbit
entry instead of waiting ~1200 s, since the curriculum at level 0.65 has
only trained coasts of up to ~40 s); 0 crashes. Training continues toward
level 1.0 (full-orbit waits).

## 2026-11-11 - ppo-zem-v13  (`fa583cac`, FINISHED: curriculum complete)

**Hypothesis:** v12 plus imitation of the expert's from-orbit flights: 20 epochs of behavior cloning before PPO and a fixed-bank BC anchor (coef 0.2) in every PPO minibatch, so the bang-bang retro burn at the gauge zero is in the policy from the start and cannot be forgotten while the curriculum repairs the touchdown; PPO is free to beat the expert where the advantage is clear (it already lands closer than the expert's 7 km). Expect the deorbit timing to hold and the from-orbit on-site rate to climb as the level passes 0.55.

**Outcome:** SUCCESS of the approach. Curriculum completed to level 1.0 at 8.4M steps (8k:0.10, 573k:0.15, 655k:0.20, 1105k:0.25, 1392k:0.30, 1515k:0.35, 1638k:0.40, 1720k:0.45, 1761k:0.50, 1843k:0.55, 2211k:0.60, 4956k:0.65, 5529k:0.70, 6225k:0.75, 6635k:0.80, 7045k:0.85, 7372k:0.90, 8192k:0.95, 8396k:1.00). From-orbit eval (on-site/soft/median miss): 0.5M:6%/6%/49km, 1.0M:12%/12%/52km, 1.5M:0%/31%/74km, 2.0M:6%/75%/176km, 2.5M:12%/88%/23km, 3.0M:0%/62%/103km, 3.5M:19%/88%/20km, 4.0M:38%/81%/19km, 4.5M:25%/62%/11km, 5.0M:81%/100%/5km, 5.5M:44%/100%/8km, 6.0M:88%/94%/2km, 6.5M:75%/81%/3km, 7.0M:31%/81%/9km, 7.5M:62%/94%/6km, 8.0M:75%/100%/5km, 8.5M:62%/100%/4km, 9.0M:31%/100%/11km. Full mission from the pad with the 5M checkpoint: 19/24 on-site, 24/24 soft, 0 crashes. Stopped at 9.1M to resume from the best checkpoint as a low-lr polishing run (v14); on-site rate between checkpoints swings 31-88% at constant lr while soft stays ~100%.

**Diagnosis:** what made it work, in order of discovery: BC warm start + fixed-bank BC anchor gave the bang-bang retro burn at the gauge zero from step 0 (pure PPO never found it); the orbit-phase zero-effort miss made the timing a dense gradient; bounded means + std floor kept exploration alive; gamma 0.9995 made waiting worth it; the hover cost made the mean policy commit to touchdown. Remaining weakness: checkpoint-to-checkpoint variance of the on-site rate.

## 2026-11-11 - ppo-zem-v14-polish  (`bcf11590`, KILLED to fold in fixes)

**Hypothesis:** polish: resume v13's best checkpoint (88% on-site from orbit) at level 1.0 with lr 1e-4 (was 3e-4), std floor 0.1 (was 0.2), BC anchor kept, 32-episode evals every 250k. Expect the on-site rate to stabilise above 80% instead of swinging 31-88% between checkpoints.

**Outcome:** stopped at 1.9M steps. 32-site from-orbit evals (on-site/soft/median miss): 0.25M:81%/97%/4.0km, 0.50M:78%/84%/3.8km, 0.75M:28%/94%/9.6km, 1.00M:84%/100%/2.8km, 1.25M:88%/94%/3.1km, 1.50M:72%/81%/1.6km, 1.75M:31%/97%/10.8km, 2.00M:88%/100%/3.6km. Best 84%/100%/2.8 km at 1M (best_84pct.zip). The 31-88% swing persisted at lr 1e-4.

**Diagnosis:** compared the best and a weak checkpoint site by site: identical deorbit timing (median gauge at burn -2.1 vs -2.7 km, same burn-start steps) but the weak one lands 8-14 km off on nearly every site where the strong one lands 0.2-5 km off, so the swing is the descent's lateral precision, not the timing. Consistent with the BC anchor (expert profile, which itself lands 7 km off target) fighting the policy gradient. v15: anchor 0.05, std floor 0.05. Separate residual failure (2/16 sites): when the site is just behind at orbit entry, the policy fires 17-18 s late instead of waiting a full orbit.

## Milestone: 92% on-site, 100% soft, 0 crashes from the pad on 48 sites (2026-11-11, v15 @ 0.5M)

Checkpoint `models/ppo-zem-v15-polish/best_91pct.zip` (from-orbit 32-site
eval: 91% on-site, 100% soft, median miss 1.1 km, native return 516 vs the
expert's ~524). Full mission from the launch pad on 48 sites: 44/48
`landed_moon_site`, 4/48 soft off-site, 0 crashes, mean mission return 3043
(autopilot 3040-3090). The 4 misses are the consecutive sites -45..-22.5 deg,
where the site sits just behind the vehicle at orbit entry: the policy fires
its retro burn 180-290 s in instead of waiting one full orbit (~1460 s) for
the next pass. Training continues at level 1.0 with the weak anchor.

## Milestone: 94% on-site from the pad on 48 sites (2026-11-11, v15 @ 2.75M)

Checkpoint `models/ppo-zem-v15-polish/best_94pct.zip` (from-orbit 32-site
eval: 94% on-site, 100% soft, median miss 2.3 km, native return 525 = the
expert's). Full mission from the launch pad on 48 sites: 45/48
`landed_moon_site`, 3/48 soft off-site (sites -45, -37.5, -30 deg: the
"site just behind at orbit entry" cases, fired 150-400 s in instead of
waiting an orbit), 0 crashes, mean mission return 3048 (autopilot
3040-3090).

## Note: v15 @ 6M checkpoint (`best_97pct.zip`)

From-orbit eval 97% on-site / 100% soft / native 533. From the pad on 48
sites: 46/48 on-site, but 1 crash (+120 deg: tank ran dry at 184 m/s, 1 km
from the site) and 1 soft off-site (-45 deg). Mean mission return 3047.
Recommended deliverable stays `best_94pct.zip` (45/48 on-site, 48/48 soft,
0 crashes, 3048): a zero-crash policy beats one extra on-site landing.

## 2026-11-11 - ppo-zem-v15-polish  (`85a14ddc`, FINISHED)

**Hypothesis:** polish 2: resume v14's best (84% on-site, 100% soft, 2.8 km) with the BC anchor weakened to 0.05 (was 0.2) and std floor 0.05 (was 0.1), lr 1e-4. The on-site swing was traced to descent precision fighting the anchor, so a weaker anchor should let the policy settle on its own precise descent while still never forgetting the retro burn.

**Outcome:** polish complete. 32-site from-orbit evals over 10M steps: on-site 88-97% (median 94%), soft 94-100%; best 97%/100%/native 533 at 10.75M. From the pad on 48 sites: best_94pct.zip 45/48 on-site, 48/48 soft, 0 crashes, mean mission return 3048 (recommended); best_97pct.zip 46/48 on-site but 1 dry-tank crash. The checkpoint swing is gone (anchor 0.05); the run began to drift after 9.5M (56% at 10M) and was stopped.

**Diagnosis:** remaining failure mode: when the site is just behind the vehicle at orbit entry (sites around -45..-30 deg) the policy fires 150-400 s in instead of waiting a full orbit; those starts are rare in the curriculum bank (only the flights whose deorbit came right after capture). Next step if pursued: oversample long-wait orbit starts, or a discrete throttle to drop the imitation anchor entirely.

## FINAL: 48/48 on-site from the launch pad (2026-11-11, v15 @ 10.75M)

Correction to the v15 entry above: the interrupt at 10M did not stop the
process; it ran on to 12.5M and was then stopped. Its 32-site from-orbit
evals between 10.25M and 12.25M: 91-100% on-site, 97-100% soft; two
checkpoints (10.75M, 11.5M) at 100%/100% with native return 541 (expert
~524). Checkpoint `models/ppo-zem-v15-polish/best_100pct.zip` flown as the
full mission from the launch pad on all 48 sites: 48/48 `landed_moon_site`,
0 crashes, mean mission return 3065 (autopilot 3040-3090). This is the
deliverable. Other preserved checkpoints: best_94pct (45/48, 0 crashes),
best_97pct (46/48, 1 crash).

## New environment: orbital_gym/ToMars-v0 (2026-11-11)

Three-stage rocket, a star at the centre of a compact system (planet year
3.9 h, Hohmann transfer 2.8 h, planet 0.35% of the star's mass), a
Mars-like target with a thin atmosphere, a departure window that does not
return within the episode. `orbital_gym/missions/to_mars.py`, presets
`STARS`/`SYSTEMS`/`ROCKETS["mars"]`, renderer system view, tests in
`tests/test_to_mars.py`. The scripted `MarsAutopilot` lands softly
(1 m/s, ~100 km off the site, 15,300 steps, 3.1 km/s spare). Things learned
building it: patched conics are useless here (the star's tide does ~1 km/s
of work during the climb-out, so the departure is planned by simulating the
full force model ahead and pricing the rest with free-arrival-time
Lambert); a free-time Lambert re-planner must not hop between arrival
times (1.8 km/s wasted before it was pinned); the moon pilot's capture loop
descends at <= 25 m/s, so capture must happen at the parking altitude.
No RL attempt yet.

## 2026-11-11 23:16 - ppo-v1-legs-ft2  (`41cca0c8`, FINISHED)

**Hypothesis:** C2 second attempt: ft1 never saw a success (the v0 policy touches down at 5-8 m/s and the 5 m/s vertical limit makes every landing a crash: 0% on-site over 1.9M steps at level 0.3). Rule curriculum: the contact limits start 8 m/s looser (13 vertical / 11 horizontal) and tighten by 1 m/s each time the probe clears 80% on-site, before the level advances; BC anchor 0.1 toward the v1 expert's 1 m/s touchdowns and its engine-off hold. Evaluation always uses the real v1 rules.

**Outcome:** level reached 1.00; final on-site 81%, soft 94%, crash 6%, median miss 5.0 km, 12,001,280 steps in 38 min

**Diagnosis:** (fill in with `python scripts/explog.py diagnosis <run> ...`) level history: 4874k:0.45, 5079k:0.50, 5201k:0.55, 5283k:0.60, 5447k:0.65, 5570k:0.70, 5857k:0.75, 6184k:0.80, 6307k:0.85, 6471k:0.90, 6594k:0.95, 6717k:1.00

**Key metrics:** final/level=1, final/on_site=0.812, final/soft=0.938, final/crash=0.0625, final/timeout=0, final/miss_km_med=5, final/rel_med=0, final/dv_mean=3.9e+03, final/native=471, final/full_mission=2.95e+03

Checkpoint `models/ppo-v1-legs-ft2/best.zip` under the v1 landing rules (legs: 5 m/s vertical,
3 m/s horizontal, 15 deg, 5 s engine-off hold). From parking-orbit entry on
32 sites: on-site 94%  soft 97%  crash 3%  median miss 2.6 km  mean full-mission return 2994. Full mission from the launch pad on 48 sites
(`fly_moon_policy.py --task moon-v1 --sites 48`): on-site 94%  soft 96%  mean mission return 3034  (autopilot alone: landed_moon_site, ~3040-3090). The run's
curriculum and evaluations are in MLflow (`python scripts/explog.py show ppo-v1-legs-ft2`).
Recorded automatically when the run ended; the diagnosis line above is the
run's own summary and may need the owner's reading of the curves.

## 2026-12-20 01:04 - mars-ppo-v1  (`a651fdd5`, FINISHED)

**Hypothesis:** Mars from the moon v15 recipe unchanged except task=mars (body-scaled reward, 5,200-step window incl. a possible full-orbit deorbit wait, BC+anchor on the 31.6k-state Mars autopilot bank, fresh init: no moon warm start since the policy was trained on moon-scaled observations/rewards and the BC pretrain already seeds a Mars-scaled init). Expect the curriculum to climb slower than the moon (longer ttl up to 4,744 vs the moon bank, thin atmosphere, bigger site 20 km) but reach a useful level; open question is whether deorbit timing is learnable. Capped at 5 envs while other agents run tests on this Mac; throughput may rise once they finish.

**Outcome:** level reached 0.65; final on-site 12%, soft 72%, crash 6%, median miss 59.0 km, 16,000,000 steps in 141 min

**Diagnosis:** level history: 332k:0.15, 870k:0.20, 1100k:0.25, 1715k:0.30, 1996k:0.35, 2329k:0.40, 2406k:0.45, 2483k:0.50, 3302k:0.55, 3532k:0.60, 5555k:0.65, then nothing for 10.4M steps. Read from the MLflow curves (`a651fdd5`), the log and the 48-site table below:

- The gate stalled, not the learning rate. The advance probe (24 deterministic episodes, threshold 80%) cleared 83-96% up to level 0.60 and then sat at 17-37% on-site from 5.6M to 16M (train/probe_on_site, 2M-step means 0.28, 0.25, 0.27, 0.18, 0.31). Training crash rate rose from 21% (level 0.5) to 43-59% at 0.65 and was still 28% at the end; the on-site rate fell 64% -> 21-25%. Level 0.65 is a start ~510 steps before touchdown (train/ttl 510-519), where the descent is no longer a short-horizon correction from an expert state.
- The policy never left the anchor. Exploration std sat on its 0.20 floor from 2M steps on (the moon's v13 recipe; the moon only dropped it to 0.05 in the polish run), BC loss was flat at 0.011-0.012 for 14M steps and the BC anchor stayed at 0.2. The Mars expert itself lands ~100 km from the site on every one of the 48 sites (autopilot row: 0% on-site, 100% soft, miss 94-106 km, a constant, not a scatter), so the 31.6k-state bank and the anchor pull the policy toward a descent that misses a 20 km site by 5 site radii. The moon expert missed by 7 km on an 8 km site, so the same anchor was harmless there. The checkpoints land 45-135 km off, i.e. between the expert's miss and the site. (Cause of the expert's constant offset not yet located; measure before assuming.)
- Evaluation noise is the 16-episode sample (one episode = 6%) on top of a policy whose failure modes swap between checkpoints: 0-31% on-site and 0-81% crash at consecutive 0.5M evals. Nothing about the policy is stable: std at the floor, a 20% on-site policy that is a coin flip on whether a given site crashes.
- Per-site failure modes, same 48 sites (table above): `best` crashes 16/48, all at 27-423 m/s relative speed on two arcs of sites (-180..-157 and +82..+172): the retro burn is mistimed or too weak, after which the lander plunges. `final` crashes only 4/48 but ends in `window_limit` on 11/48 sites (-180..-165 and +120..+172): it never fires the deorbit within the window (rel 33-666 m/s, native return ~0), which is the long-wait case the moon polish also found; those starts have ttl > 2000 steps and the curriculum, stuck at 0.65 (ttl ~510), never trains them. Fuel is not the limit (dv 1.8-5.5 km/s of ~11.7 km/s, no fuel terminations).

Both checkpoints and the autopilot flown over the same 48 sites (`scripts/train_moon_rl.py --task mars --eval 48 --model <ckpt>`; the autopilot is `MarsAutopilot` from parking-orbit entry, `nominal=True`, seed 12345):

| policy | on-site | soft | crash | window_limit | median miss | median rel speed |
|---|---|---|---|---|---|---|
| `best.zip` | 25% (12/48) | 67% (32/48) | 33% (16/48) | 0 | 83.3 km | 12.0 m/s |
| `final.zip` | 12% (6/48) | 69% (33/48) | 8% (4/48) | 23% (11/48) | 55.3 km | 10.8 m/s |
| MarsAutopilot | 0% | 100% | 0% | 0 | 99.8 km | 1.0 m/s |

(`soft` counts landed_mars and landed_mars_site.) The refactored code (packages/, `reference_recipe`) reproduces the old-code per-site outcomes line for line for both checkpoints (identical termination, relative speed, miss, dv and native return on all 48 sites), so no recipe change was needed for Mars; the 52-dim observation is the native 44 + guidance channels.

**Next experiment (proposed, not launched):**
1. Measure the expert's ~100 km constant offset first (signed along-track miss of the autopilot per site, and of the bank's touchdown states vs their `site` field). If it is an aiming bias, fix the expert (or relabel the bank's site to where it touched down) before any more training: 0% on-site experts cannot teach an on-site policy.
2. Then rerun with the anchor off or decayed (`--bc-coef` 0.2 -> 0.05 by level 0.5) and `--std-floor` 0.05, since the anchor is the only thing holding the policy at the expert's miss.
3. Gate the curriculum on what blocks it: lower `--threshold` to 0.5 for Mars or step the level by ttl instead of 0.05 so the long-wait starts (ttl > 2000) enter the mix before level 1.0; oversample them (the moon polish note proposed the same).
4. Evaluate on 48 sites every 1M steps instead of 16 every 0.5M, so a 6% step is not the headline.
5. More envs (this run was capped at 5 while other jobs ran, 16M steps in 141 min): 8+ envs and 25M steps once 1-3 are in.

**Key metrics:** final/level=0.65, final/on_site=0.125, final/soft=0.719, final/crash=0.0625, final/timeout=0.219, final/miss_km_med=59, final/rel_med=6.45, final/dv_mean=3.11e+03, final/native=211, final/full_mission=2.07e+03

Checkpoints `models/mars-ppo-v1/{best,last,final}.zip` (+ `_vecnorm.pkl`; gitignored,
held in the `mit-919` worktree). Trained on the pre-0012 code (recipe baked into the task env, not wrappers);
`MarsLandingFromOrbit-v0` + `reference_recipe(env)` flies them unchanged.

## 2026-12-20 03:07 - mars-ppo-v2-smoke  (`023e5d0e`, FINISHED)

**Hypothesis:** smoke for mars-ppo-v2

**Outcome:** level reached 0.20; final on-site 0%, soft 0%, crash 100%, median miss 190.2 km, 303,104 steps in 3 min

**Diagnosis:** (fill in with `python scripts/explog.py diagnosis <run> ...`) level history: 81k:0.15, 286k:0.20

**Key metrics:** final/level=0.2, final/on_site=0, final/soft=0, final/crash=1, final/timeout=0, final/miss_km_med=190, final/rel_med=87.6, final/dv_mean=3.73e+03, final/native=-95, final/full_mission=1.77e+03

## 2026-12-20 - MIT-988: the Mars autopilot's 100 km offset (cause and fix)

**Symptom:** `MarsAutopilot` landed soft but 94-106 km from every site (0% on-site, MIT-919).

**Measurement** (`MarsLandingFromOrbit-v0` flown from orbit entry, 48 sites, `nominal=True`, seed 12345): the miss is purely along-track, the touchdown 95-106 km *behind* the site (cross-track ~0), for every site. From the deorbit burn to touchdown the vehicle sweeps 0.05 rad (of Mars's 340 km radius) around the planet, while the site, tidally locked to Mars and so carried round the star at the body's orbital rate (the compact system's year is 3.9 h), moves 0.145-0.161 rad the same way during the ~600 s fall. The deorbit trigger fired with the site `DEORBIT_LEAD = +0.20` rad ahead, a constant tuned for the moon (where the site's motion nearly cancels the sweep: 0.05 swept, 0.10 moved the other way, 6-7 km residual). On Mars the net is 0.20 + 0.15 - 0.05 = 0.29 rad = 99 km: exactly the observed miss. Not a frame mix-up, not drag (touchdown happens a measured 0.05 rad after the burn, drag is negligible), not burn timing.

**Fix:** the Mars pilot's lead is now the net one, `DEORBIT_LEAD = -0.10` (fire with the site 0.10 rad *behind*), and the moon pilot's trigger is written as a window around its lead (`-DEORBIT_WINDOW < wrap(ahead - LEAD) <= 0`, window 0.20), which for the moon's +0.20 is the old `0 < ahead <= 0.20` (moon goldens, replays and fingerprints are unchanged).

| `MarsLandingFromOrbit-v0` autopilot, 48 sites | before | after |
|---|---:|---:|
| on-site (<= 20 km) | 0% | 98% (47/48) |
| soft | 100% | 100% |
| median miss | 99.8 km | 3.4 km |
| mean dv | 2414 m/s | 2410 m/s |
| mean from-orbit return | 257 | 504 |

The one miss is site -127.5 deg at 25.9 km (the start already sits inside the deorbit window, so the burn fires at the window edge). `ToMars-v0` full mission (default site): `landed_mars` -> `landed_mars_site`, 15296 -> 15502 steps, return 2126 -> 2377. README benchmark rows: ToMars-v0 autopilot 0% -> 88% (7/8), MarsLandingFromOrbit-v0 autopilot 0% -> 100% (16/16).

**Regenerated** (everything else byte-identical): `tests/golden/MarsLandingFromOrbit-v0.json` and `ToMars-v0.json`, `tests/golden/replays/ToMars-v0.json.gz` (the TS replay test reads it, no expectation edits needed), the Mars start bank `packages/orbital-gym/src/orbital_gym/data/mars_v0_starts.npz` (it stores the expert's deorbit/descent states, actions and touchdown angles, so it depends on the pilot; `generator_commit` is `+dirty`) and `web/data/mars_v0.bin.gz`, plus `tests/test_pilot_fingerprints.py`'s Mars row.

## mars-ppo-v2  (`a2a99165`, RUNNING)

**Hypothesis:** v1 never left its anchor because the expert it was anchored to missed the site by 5 site radii. With the expert fixed (47/48 on-site), the same recipe plus a weaker anchor (BC coef 0.2 -> 0.05), a lower exploration floor (std 0.20 -> 0.05) and an easier curriculum gate (threshold 0.8 -> 0.5) should clear the stall at level 0.65 and put the policy on the site. Long-wait starts are already oversampled by the bank sampler (half of the starts are drawn from the newest 15% of the level's ttl band), so no flag was added. 48-site eval every 1M steps.

- Started: 2026-12-20 03:11 local; PID 61623 (own session, survives the shell); expected finish ~05:20 local (3.4M steps after 17 min, ~200k steps/min).
- Log: `runs/mars-ppo-v2.log` in the `mit-988` worktree (`/Users/user1/Ark/Development/active/orbital_wt/mit-988`; the log prints at each eval). Checkpoints `models/mars-ppo-v2/` in that worktree.
- MLflow run `a2a99165f34d4ec8ad784d800e4f2e46` in the main store (`ORBITAL_MLFLOW_DIR=/Users/user1/Ark/Development/active/orbital_ai_gym`). A 300k-step smoke run (`mars-ppo-v2-smoke`, `023e5d0e`) ran clean first.
- Launched from commit `6fc09bb` (this branch before merging MIT-901/986: old unnamespaced ids and `LandingEnv`-based practice envs; numerics are bit-exact across those refactors). The run keeps its already-imported code; later merges do not affect it.
- Command (`runs/launch-v2.sh`): `python scripts/train_moon_rl.py --task mars --name mars-ppo-v2 --steps 25000000 --envs 8 --bc-coef 0.05 --std-floor 0.05 --threshold 0.5 --eval-every 1000000 --eval-episodes 48`

**Outcome (partial, run lost at 6M):** the run died at ~03:41 after its 6M eval, when PR #42 was merged with `--delete-branch` and the helper removed the `mit-988` worktree the run lived in (checkpoints included; the MLflow rows survive). 48-site evals at 1M-6M: on-site 20.8%, 0%, 27.1%, 25%, 6.3%, 0%; curriculum level stuck at 0.65 from 2.7M on (probe 0.25). Same plateau as v1 despite the fixed expert, so it was not relaunched as-is: see mars-ppo-v3.

## 2026-12-20 - MIT-993: why the Mars curriculum stalls at 0.65 (measured)

**Hypothesis (ticket):** at level 0.65 the start window first includes the deorbit burn, so the policy has to learn burn timing at once.

**Verdict: the location is right, the mechanism is not.** The burn is already in the window from level 0.50, and the policy clears 0.50-0.60. What stalls it is the *coast* starts: bank states before the burn (mode `moon_orbit`) get a uniformly re-randomised site, so the policy has to wait for its own burn window (up to an orbit) and then time the burn; the expert's states say nothing about that. The share of such starts grows 6% -> 36% between 0.50 and 0.65 and the policy is ~0% on-site on them, so the gate (a mix average) hits a ceiling of (1 - coast share) x ~0.8.

Bank (`mars_v0`, 31,826 states, 24 flights): coast `moon_orbit` ttl 591-4769, burn `deorbit` ttl 580-676 (~9 steps per flight), powered descent `pdescend` ttl 1-669; `descent_len` 676. Starts as the trainer samples them (20,000 draws per level, `LandingFromOrbit._sample_entry`):

| level | ttl cap | coast (random site) | burn | descent | mean window |
|---|---|---|---|---|---|
| 0.45 | 554 | 0% | 0% | 100% | 796 |
| 0.50 | 646 | 6.0% | 5.2% | 88.8% | 1115 |
| 0.55 | 669 | 12.8% | 7.1% | 80.1% | 1407 |
| 0.60 | 693 | 24.8% | 7.4% | 67.8% | 1923 |
| 0.65 | 716 | 35.9% | 5.7% | 58.4% | 2392 |
| 0.70 | 1295 | 74.3% | 0.5% | 25.2% | 4049 |
| 0.80 | 2453 | 86.8% | 0.2% | 13.0% | 4610 |
| 1.00 | 4769 | 93.2% | 0.1% | 6.7% | 4898 |

v1 `best.zip` through `reference_recipe`, 48 deterministic episodes per level, the trainer's own start sampler (not the 48-site nominal eval):

| level | on-site | crash | window_limit | coast share | on-site on coast starts | on-site on other starts |
|---|---|---|---|---|---|---|
| 0.00-0.45 | 60-94% | 0-19% | 0-21% | 0% | - | 60-94% |
| 0.50 | 75% | 15% | 0% | 17% | 0% | 90% |
| 0.55 | 62% | 21% | 6% | 21% | 0% | 79% |
| 0.60 | 58% | 27% | 6% | 25% | 0% | 78% |
| 0.65 | 54% | 38% | 2% | 33% | 6% | 78% |
| 0.70 | 19% | 67% | 2% | 77% | 5% | 64% |
| 0.80 | 10% | 69% | 2% | 88% | 2% | 67% |
| 1.00 | 6% | 69% | 0% | 94% | 0% | 100% |

No `escaped` anywhere. Failures on coast starts are crashes (33 of 45 at level 1.0; median relative speed 370-610 m/s, median miss ~200 km): the policy *does* burn (median dv ~1000 m/s, never "no burn") but at the wrong orbital phase for the site, and the descent then arrives far from it. Non-coast starts fail rarely (8 crashes, 13 window_limit of 191 at levels >= 0.5). MLflow, train/probe_on_site by level: v1 0.59 (0.50), 0.62 (0.55), 0.40 (0.60), 0.26 (0.65, 2021 probes); v2 0.42, 0.33, 0.30, 0.25 (378 probes); `train/ttl` at 0.65 is 511-513 because most draws are the below-cap half. The cap then jumps 716 -> 1295 at 0.70 (74% coast).

Control: the same v1 policy on coast starts that keep the expert's own site (known time to the burn) gets 30-56% on-site at levels 0.50-0.65 where the random-site starts give 0-6%, without any retraining.

**Fix (this PR):** `LandingFromOrbit(coast_random_from, coast_random_ramp)` (and `TrainConfig`, `--coast-random-from/-ramp`): below `from` a coast start keeps the expert's site (window = ttl + slack, burn a known number of steps away); the share with a re-randomised site ramps 0 -> 1 from `from` to `from + ramp`. Default 0 = always re-randomised, the old behaviour and RNG stream, so goldens, the reference rows and the TS port (`web/src/practice.ts`) are untouched (the knob is training-only; not ported). Test: `tests/test_landing.py::test_coast_starts_keep_the_expert_site_below_coast_random_from`.

## mars-ppo-v3  (`2f91145c`, finished)

**Hypothesis:** with coast starts expert-consistent through level 0.70 and the random-site share ramped in over 0.70-0.95, the policy learns the burn timing on starts where it can be learned before it has to find the burn window itself, and the level passes 0.65. Everything else as v2 (fixed expert, BC 0.05, std floor 0.05, threshold 0.5).

- Started 2026-12-20 04:25 local; PID 49942 (own session), ETA ~06:35 local (v2 ran ~200k steps/min with 8 envs).
- Durable run directory `/Users/user1/Ark/Development/active/orbital_runs/mit-993` (branch `exp/mit-993-mars-curriculum`, never merged; commit `778a998` = PR commit `997858f`); log `runs/mars-ppo-v3.log`, checkpoints `models/mars-ppo-v3/`; MLflow run `2f91145c1d06413293700ff1e6fea946` (`ORBITAL_MLFLOW_DIR=/Users/user1/Ark/Development/active/orbital_ai_gym`). A 300k smoke (`mars-ppo-v3-smoke`) ran clean first.
- Command (`runs/launch-v3.sh`): `python scripts/train_moon_rl.py --task mars --name mars-ppo-v3 --steps 25000000 --envs 8 --bc-coef 0.05 --std-floor 0.05 --threshold 0.5 --coast-random-from 0.7 --coast-random-ramp 0.25 --eval-every 1000000 --eval-episodes 48`

**Outcome (25M steps, finished):** the stall moved from 0.65 to 0.75, it did not go away. The curriculum passed 0.65 at 2.4M steps (v1/v2 never did), reached 0.70 at 3.3M and 0.75 at 4.0M, and stayed at 0.75 for the remaining 21M steps. 48-site evals every 1M, on-site: 21%, 2, 4, 8, 2, 2, 4, 2, 2, 0, 0, 2, 0, 0, 4, 2, 2, 0, 0, 2, 0, 4, 2, 6, 2% (0-8% from 2M on). Last eval (25M): on-site 2.1%, crash 44%, median miss 348 km (the 23M/24M evals crashed 75%/67%); the trainer's final summary line (a different 32-site set) 3%, crash 38%, miss 372 km. So with the site known to the expert's timing (levels < 0.70) the policy learns the descent, but as soon as coast starts re-randomise the site it cannot time its deorbit burn: nothing in the observation says when the burn window for that site opens (MIT-993 stall analysis).

## mars-ppo-v4  (`2eecb4fb`, finished)

**Hypothesis:** v3's remaining failure is burn timing on coast starts with a random site. Give the policy the quantity the expert times its burn by: `GuidanceChannels(phase_pilot=MarsAutopilot)` (`--phase-obs`, MIT-996; a wrapper aid per decision 0012, the env observation, goldens, replays and the TS port are unchanged) appends 4 channels read from the pilot's own trigger (`MoonAutopilot.deorbit_phase_error`, no duplicated geometry): `err/pi` (the site's lead over the craft minus `DEORBIT_LEAD`, wrapped; the pilot burns while -0.20 < err <= 0, so 0 is the burn point), time until the window opens / 3600 s (0 inside it, capped at 2; estimated from the mean motion, a few percent of an orbit off), `passed` (err <= -0.20: the window is gone, wait one more orbit) and `coasting` (1 while in the parking orbit, 0 once burning or descending, where the other three are 0). Observation 52 -> 56 dims, so a fresh start (no v3 warm start). Everything else as v3.

**Check before training** (48 bank coast starts, level 1.0, random site, expert pilot started in `moon_orbit`; table in the MIT-996 PR): the pilot burned in all 48; the channel's `err` at the burn step was within 0.01 rad of 0 in 46 (the other two began inside the window, err -0.15 and -0.18, i.e. the pilot fires at once) and the burn step always satisfied -0.20 < err <= 0. The time-to-window estimate is a rough companion (median +93 s, up to 640 s off for a ~3,300 s orbit).

- Started 2026-12-20 07:55 local; PID 3407; 25,001,984 steps in 159 min (the CPU was shared with the MIT-922 job).
- Durable run directory `/Users/user1/Ark/Development/active/orbital_runs/mit-996` (branch `exp/mit-996`, never merged; the feature commit cherry-picked from the PR); log `runs/mars-ppo-v4.log`, checkpoints `models/mars-ppo-v4/`; MLflow run `2eecb4fbe03c4bd48b8728d345d0bfe0` (`ORBITAL_MLFLOW_DIR=/Users/user1/Ark/Development/active/orbital_ai_gym`). A 300k smoke (`mars-ppo-v4-smoke`, `6b109695`) ran clean first. Evaluating a v4 checkpoint needs `--phase-obs` too.
- Command (`runs/launch-v4.sh`): `python scripts/train_moon_rl.py --task mars --name mars-ppo-v4 --steps 25000000 --envs 8 --bc-coef 0.05 --std-floor 0.05 --threshold 0.5 --coast-random-from 0.7 --coast-random-ramp 0.25 --phase-obs --eval-every 1000000 --eval-episodes 48`

**Outcome (25M steps):** the phase channel fixed aiming, then the policy unlearned braking. The curriculum reached 0.80 (3.56M steps) and stayed there. 48-site eval every 1M, on-site: 6.3%, 35.4%, **39.6% (3M, `best.zip`)**, 0, 0, 8.3, 0, 25, 0, 8.3, 0, 2, 12.5, 4, 10, 15, 0, 10, 2, 0, 0, 0, 0, 0, 2.1% (25M). `final.zip` on the 48 sites: on-site 6% (3/48), crash 73%, window_limit 19%, median miss 65 km, median relative speed 642 m/s (the trainer's own 32-site line: 9%, crash 69%, 67.6 km; v3 for comparison: 2%, miss 348 km).

`best.zip` (3M) vs v1 `best.zip`, benchmark protocol (`scripts/benchmark.py --phase-obs`, 16 sites, native score) and the 48-site grid (`train_moon_rl.py --eval 48`):

| policy | benchmark 16 sites: success / native return | 48 sites: on-site / soft / crash | median miss | note |
|---|---|---|---|---|
| v1 `best` | 31% (5 site, 5 soft off-site, 6 crashed) / 204 | 25% / 67% / 33% | 83 km | |
| v4 `best` (3M) | 31% (5 site, 11 crashed) / 96 | 40% / 46% / 54% | 12.8 km | aims 6x better, crashes more |
| v4 `final` | - | 6% / 8% / 73% | 65 km | 9 window_limit |

On the protocol's 16 sites the two tie at 31%; on 48 sites v4 `best` is 15 points ahead and the median miss falls from 83 km to 13 km. The soft rate is lower (46% vs 67%): v4 best is the better aimer and the worse lander.

**Diagnosis** (MLflow `2eecb4fb`, 200k-step buckets; no single optimiser event, a slow drift plus one curriculum step):

- *What changes first is the curriculum, not the optimiser.* Level 0.75 from 2.2M to 3.56M (train on-site 0.36-0.40, eval 35-40%); the probe (24 episodes, threshold 0.5) then passed and the level went to 0.80, where the mean start window grows 1,400 -> 1,750-2,000 steps (`train/ttl`, `train/len`) and the on-site rate falls 0.37 -> 0.25 (3.8M) -> 0.13 (4.0M). The next eval, 4M, is 0%. The level never moved again (train on-site 0.04-0.17, the probe is only run above 0.25).
- *The optimiser is quiet.* approx_kl 0.008 -> 0.009 at 3-4M (0.027 only at 25M), no spike; value-loss falls 0.2 -> 0.1 -> 0.01 and explained variance rises 0.88 -> 0.99 (the critic fits a policy that crashes the same way every time); the BC loss is flat at 0.016-0.027 with the anchor fixed at 0.05 (it never decayed and never pulled the policy back: the expert's actions are not the loss anymore). Exploration std falls monotonically 0.33 -> 0.22 (3M) -> 0.11 (10M) -> 0.054 (25M, the floor is 0.05), policy entropy with it, with `ent_coef` 0. clip_fraction was not logged in v4 (now it is).
- *The slow part: dv spent per episode (train/dv) falls 4,400 m/s (3M) -> 3,100 (10M) -> 2,400 (12M) -> 1,100 (23M) while the impact speed rises 60 -> 650 m/s.* The policy learns to burn less.
- *Why, from the reward (`ShapedLandingReward`).* The crash penalty is `4 + 6 * min(1, v / 300)`, flat above 300 m/s, and the shaping potential telescopes to 0 at any termination, so a crash at 650 m/s costs exactly what a crash at 300 m/s costs; the only per-m/s gradient left on a failing trajectory is the fuel cost (0.0005 per m/s), which pays for burning less. Measured on the same 48 sites with the trainer's own reward (`best` vs `final`): crashed episodes score -3.29 for `best` (crash at 112 m/s, tank empty) and -2.93 for `final` (crash at 647 m/s, 3.7 km/s of dv left): **the reward prefers the late checkpoints' failures to the peak's failures** by 0.36 per episode, and while on-site is 5-13% of starts the expected gain from braking right (10+ times a few percent) is smaller than the 1.6 saved by not burning.
- *Best vs final, same 48 sites, medians:* `best` crashes 26/48 with its tank empty (dv remaining 0 of 5,456 at entry; spent 5,456, rel speed 112 m/s, 6.3 km altitude with 60 s left): it burns through the whole tank (the 26 crashes are the flights that ran dry), while its 19 on-site landings used 3.3 km/s and finished with 2.2 km/s left. `final` crashes 35/48 and times out on 9, with 3.7 km/s (68%) of the dv unspent (spent 1.7 km/s): at 60 s before impact it is at 811 m/s, 42 km up, throttle 0.41 with the engine on 60% of the time, thrust axis 74 degrees off retrograde. The deorbit burn is the same (113 vs 114 m/s of dv before the path first hits the surface), so the deorbit and the phase channel still work; the failure is the descent: it fires, but not along retrograde, and arrives with the fuel it did not spend (its 3 on-site landings have the thrust axis 9 degrees off retrograde in the last minute, its crashes 74).
- *Side finding:* the trainer builds the reward from `TrainConfig.reward` (the moon's scales: v_scale 1,100, d_scale 400 km, soft_scale 20 km) for every task, so `REWARD_SCALES["mars"]` is never applied to training (v1-v4 all trained on the moon scales). Not changed here: v5 warm-starts a critic fitted to them.

## mars-ppo-v5  (`d7ba9218`, RUNNING)

**Hypothesis:** v4's collapse is a reward problem, not an optimiser one (diagnosis above): the crash penalty is flat above 300 m/s, so nothing but the fuel cost shapes the braking burn once on-site is rare, and the policy learns to burn less. Grade the crash penalty out to 900 m/s (`--r-crash-v-ref 900`: 4 -> 10 over 0-900 m/s, 0.0067 per m/s, 13x the fuel cost of the same m/s of dv), so a 650 m/s crash is worse than a 110 m/s one. Warm-start from v4 `best.zip` (3M, level 0.75; obs shape unchanged, 56 dims) with `--level0 0.75`, and take the other measured drifts out: `--lr 1e-4` (polish setting, fresh optimizer on a new reward), `--std-floor 0.1` (std fell to the 0.05 floor with `ent_coef` 0), `--probe-episodes 48` (the 24-episode probe passed the 0.75 -> 0.80 gate on a lucky half). The anchor stays at 0.05 (flat, not implicated). Not tried, and why: a `target_kl` (approx_kl never spiked), checkpoint rollback (the 48-site eval swings 0-25% between neighbouring evals, so a rollback trigger would fire on noise), a terminal-descent reward term (the graded crash penalty is the minimal version of it; add if v5 still hovers).

- Started 2026-12-20 11:02 local; PID 61403 (`start_new_session`); 20M steps at ~100k steps/min with the CPU shared with MIT-922 and a few other jobs (smoke: 303k in 3 min), ETA ~14:20 local.
- Durable run directory `/Users/user1/Ark/Development/active/orbital_runs/mit-999` (branch `exp/mit-999`, never merged; the PR's code cherry-picked); log `runs/mars-ppo-v5.log`, checkpoints `models/mars-ppo-v5/`, start checkpoint `models/v4-start/best.zip`; MLflow run `d7ba921812a243399322ff39a3e561d0` (`ORBITAL_MLFLOW_DIR=/Users/user1/Ark/Development/active/orbital_ai_gym`). The 300k smoke (`mars-ppo-v5-smoke`, `68bbed53`) ran clean (eval at 300k: on-site 33%, crash 0%, miss 34 km). Evaluate with `--phase-obs`.
- Command (`runs/launch-v5.sh`): `python scripts/train_moon_rl.py --task mars --name mars-ppo-v5 --steps 20000000 --envs 8 --resume models/v4-start/best.zip --level0 0.75 --lr 1e-4 --bc-coef 0.05 --std-floor 0.1 --threshold 0.5 --probe-episodes 48 --coast-random-from 0.7 --coast-random-ramp 0.25 --phase-obs --r-crash-v-ref 900 --eval-every 1000000 --eval-episodes 48`
- Watch: eval on-site at 1M steps vs v4's 40% peak, `train/dv` (should stay >= 3,000 m/s, not slide), `ppo/clip_fraction` (now logged), level past 0.80.

Outcome: pending.

## 2026-12-20 - MIT-922: SAC and TD3 on the practice ladder  (FINISHED)

Four runs of `scripts/train_offpolicy.py` (2M steps, 2 envs, 256x256 nets, UTD 0.25, buffer 1M, `exp/mit-922` at the PR's code, durable dir `/Users/user1/Ark/Development/active/orbital_runs/mit-922`, logs in `logs/`). Moon: `MoonLandingFromOrbit-v0` under the PPO recipe and curriculum, **no BC warm start or anchor**. Orbit: `TwoStageToOrbit-v0`, native env. MLflow (experiment moon-landing): `sac-moon-mit922` `0f109562`, `td3-moon-mit922` `8de8c5a1`, `sac-orbit-mit922` `937262ae`, `td3-orbit-mit922` `2e1dd0f0`. Hypotheses: moon, replay plus a tanh-bounded action might escape the engine-off trap PPO needed BC and a std floor for (expect to trail PPO 16/16 and the autopilot 81%); orbit, the late sparse duration reward makes the off-policy learners less reliable than the pilot (100%).

Benchmark protocol (`scripts/benchmark.py`, no `--phase-obs`, no VecNormalize file needed: none was saved) on `best.zip` and `final.zip`. `best` is the trainer's own pick from its periodic evals (every 200k steps); the step is read from the run log and the trainer's selection rule (moon: on-site + 0.1 x soft; orbit: success + 1e-6 x return).

| run | ckpt | best at step | success | return | dv (m/s) | steps | outcomes |
|---|---|---:|---:|---:|---:|---:|---|
| sac-moon | best | 1.4M | 0% | -47 | 7444 | 216 | crashed 14, landed_moon 2 |
| sac-moon | final | 2M | 0% | -312 | 9149 | 1595 | window_limit 12, crashed 2, escaped 2 |
| td3-moon | best | 1.4M | 44% | 357 | 8710 | 231 | landed_moon_site 7, landed_moon 8, crashed 1 |
| td3-moon | final | 2M | 38% | 312 | 8749 | 295 | landed_moon_site 6, landed_moon 8, crashed 2 |
| sac-orbit | best | 0.6M | 0% | 3934 | 6888 | 4000 | time_limit 8 |
| sac-orbit | final | 2M | 0% | -105 | 6888 | 642 | crashed 8 |
| td3-orbit | best | 1.6M | 100% | 3930 | 5321 | 4000 | time_limit 8 |
| td3-orbit | final | 2M | 0% | 2399 | 6888 | 2891 | crashed 8 |

(The best steps for the moon runs and sac-orbit are inferred from the log and the selection rule, not recorded by the trainer. The success of the `best` rows is a pick on the same 16 or 8 protocol episodes it is scored on, so it is optimistic.) Rows are in the README and `docs/benchmark.md` tables.

**td3-moon (FINISHED):** 38% on site at 2M (best 44%), 94% soft landings, the curriculum reached level 0.85. It lands softly but misses the 20 km site by a median 218 km (best at 1.4M: 54 km). *Takeaway: TD3 learns the descent without BC, but not to aim; PPO plus BC (16/16) is far ahead.*

**sac-moon (FINISHED), failure mode:** on-site 0% in every eval. The policy never learned a landing: early evals (200k-800k) are 0% crash with the engine essentially off (miss 270-850 km, native about -10); from 1.0M it burns and crashes (62-100% crash at 1.0-1.6M, miss falling to 33 km at 1.6M); in the last 400k the miss grows to 975 km then 2,920 km (2M) and 12 of 16 benchmark episodes end `window_limit` (it flies a wide coast and never commits to a deorbit burn), with 2 `escaped`. Meanwhile its training-curriculum on-site was 83% at easy levels (level 0.60 at 1.5M, vs TD3's 0.85), so it solved the easy starts and did not carry over to the full distribution. *Takeaway: SAC without BC falls into the engine-off/escape trap PPO needed BC for.* Not diagnosed beyond the eval curve: entropy and alpha were not inspected.

**td3-orbit (FINISHED), collapse after 1.6M:** eval success 0, 0, ... then **100% at 1.6M** (return 3,930, 8/8 `time_limit` = in orbit), then 0% at 1.8M (return 3,865) and 0% at 2M (1,660); the final weights crash 8/8 (return 2,399 on the benchmark). Returns were already 3,800-5,100 from 1.0M, so it was circling the success boundary rather than holding it. The 1.6M policy is `best.zip` and still scores 100% on the benchmark (same episodes). *Takeaway: TD3 can reach orbit on this env but does not keep it; the success is checkpoint luck unless the best checkpoint is kept.*

**sac-orbit (FINISHED):** 0% success in every eval; returns jump between -101 and 3,900 (best 3,934 at 600k = survives 4000 steps without orbit); at 2M it crashes 8/8. *Takeaway: SAC on the sparse duration reward never reaches orbit; the autopilot (100%) is far ahead.*

Follow-up ideas (no tickets opened): SAC/TD3 with the BC warm start and anchor, to make the comparison with PPO like for like; save a checkpoint on every new best by on-site success, not only on the coarse 200k grid; evaluate TD3-orbit 1.4M-2M checkpoints every 50k to see whether the collapse is a slow drift or a step; lower UTD, target-policy smoothing or a smaller LR to hold the orbit policy; inspect SAC's alpha and policy entropy on the moon; shaped orbit reward (the native one is sparse and late); more than one seed per run (each row here is one seed).
