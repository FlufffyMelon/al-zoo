# Research agenda

The lab notebook for this autoresearch effort. Target: raise eval **success_pct**
(secondary: avg_pct_opt_energy) above the in-sim control (`exp00`). Each idea below
becomes one `expNN` (one commit off `ar-base`). Keep changes minimal and isolated
so a win is attributable to a single lever.

Efficiency is a **secondary** axis (see README "Efficiency / cost axis"): record
`conv_epochs` (cycles to the control's final val force_mae), `iters`, and `ft_min`
for every run, but **accuracy decides keep/discard** — speed only breaks ties
between accuracy-equivalent runs. Ideas that primarily target *faster* convergence
(rather than higher accuracy) are tagged ⚡ below; a ⚡ idea is a `keep` only if it
holds accuracy AND cuts `conv_epochs`/`iters`.

This file is iterated as results come in: promote what works toward the baseline,
prune dead ends, add new directions the data suggests.

## Method discipline

- One hypothesis per experiment. If a change touches two levers, it can't be
  attributed — split it.
- Always run `exp00` (control) first; every delta is measured against it, not the
  real-AL reference.
- A change is a `keep` only if success_pct improves beyond run-to-run noise (we
  don't yet know the noise floor — `exp00` + one repeat will estimate it; treat
  <~0.3pp as noise until measured).
- When a `keep` lands, re-baseline (`ar-base` → winner) before stacking the next.

## Backlog (prioritized)

### Tier 1 — loss & training signal (cheapest, highest expected leverage)
1. **Force-loss robustness.** The MVE force loss is NLL (`NLLLossMVE`); outlier
   high-force conformations may dominate. Try a robust/clamped NLL or a
   Huberized mean term. Hypothesis: steadier gradients → better optimized geometry.
2. **Energy/force loss balance.** `force_loss_coef=0.01`, `energy_loss_coef=1.0`.
   success_pct depends on geometry (forces). Sweep the ratio *in code* with a
   schedule (warm up force weight over cycles) rather than a static value.
3. **Variance regularization.** Add a small penalty/target on predicted variance so
   the MVE head stays calibrated as it fine-tunes (ties into the adaptive-threshold
   work). Hypothesis: better-calibrated variance → better DFT-flag targeting in
   real AL, and a smoother loss landscape in sim.

### Tier 2 — optimization dynamics
4. **Optimizer reset policy.** ⚡ `reset_optimizer_per_cycle` — test carry-over vs
   reset of AdamW moments across AL cycles (the scheduler already restarts).
   Carry-over may converge in fewer cycles.
5. **Weight averaging.** EMA / SWA of model weights over the last epochs of each
   cycle; eval the averaged weights. Cheap, often a free win on stability.
6. **Scheduler shape.** ⚡ Replace warmup→cosine-restart with a flatter or
   one-cycle profile; test `warmup_fraction` and `min_lr` in code. Primary lever
   for reaching target val force_mae in fewer epochs.

### Tier 3 — architecture (MVE head & readout)
7. **Separate variance head.** Decouple the variance predictor from the mean
   (energy/force) head so calibrating uncertainty doesn't perturb the force mean.
8. **Readout capacity / activation.** Modest capacity bump or activation swap in
   the DimeNet++ readout; watch for overfitting in the short sim.

### Tier 4 — data / replay strategy
9. **Prioritized replay.** Sample the replay buffer by predicted variance (or
   recency) instead of uniform; bias fine-tuning toward hard conformations.
10. **Base-dataset mix.** Vary how base-dataset samples vs AL-collected
    conformations are interleaved per cycle.

## Open questions to resolve early
- Noise floor of eval success_pct (run `exp00` twice).
- Sim wall-clock per finetune at the current settings → how many experiments/round
  are realistic.
- Does the adaptive-threshold code (just landed) interact with any of the above in
  sim, or is it inert in simulation (no live collection)? Confirm before Tier 3.

## Log
- (fill as rounds complete: round → experiments → what we learned → next focus)
