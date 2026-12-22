# Looped Transformer for LPatchTST — Decoder-Side Prediction-Space Recurrence

**Goal:** Add a recurrent (weight-tied) refinement loop to LPatchTST so that inference-time
compute becomes a tunable dial, and so per-bar adaptive depth can spend more iterations on
ambiguous bars and fewer on easy ones.

**Status of research:** 13 primary papers read directly via alphaXiv (IDs below). Where the
user's `looped_transformers_report.md` and the primary sources disagree, this plan follows the
**primary sources**; two such disagreements are recorded in §1 and are deliberate deviations.

---

## 1. Findings that shape this plan (read this first)

### 1.1 Deviations from the user's report — deliberate, and why

| Report says | Primary source says | This plan |
|---|---|---|
| §3.1 "Two carry streams … beat a single unified-state design over 10 evals"; §6 pitfall "Single carry stream → worse" | 2610.23036 controlled ablation: shared-module H/L = **3 gains / 3 losses >1pt**, worst case MATH500 **−7.20**; random init = **2 gains / 4 losses**, "no consistent advantage"; **z0 = e** (input-initialized) beats random init on 6/10 | **No H/L streams. No random init.** z0 = e (the learnable query embedding). The repo's existing 2-stream mHC is *not* an H/L hierarchy (it is a lane-mixing mechanism) and is left untouched. |
| §3.1 "Input injection every loop" as a single rule | 2609.36636: **Dense** initial-state injection collapses catastrophically under extrapolation (overall 36.85→31.42 at 2× depth on Qwen3-0.6B). Lightweight **Channel-wise** forms are safe. **History-state** injection (relative state differences) + **timestep** conditioning is the recommended pairing (37.30 overall at 3× depth, best of all variants) | Inject **channel-wise history-state** (relative differences), **not** dense. Do not re-inject the static initial state. Add **loop-index (timestep) conditioning**. |
| §3.3 "Fixed loop count for every token underperforms" — framed as per-token | 2608.18222: what matters is the **dynamical regime** (settling / marginal / drift), and a **terminal fixed-point objective** is the training term that flips drift→settle. Measured Huginn-3.5B as **normalized-marginal** — i.e. extra depth gave *limited* benefit even in the flagship looped model | Treat depth as a **per-sample** budget (one forecast per bar), not per-token. Add a **fixed-point/settling objective** and **instrument the regime** before claiming any gain. |
| §5 "Retrofitting frozen checkpoints… use Euler-step + damped sub-step" | 2605.23872: naive re-application degrades (toy MSE 2.88 vs 0.015 baseline); damped Euler fixes it. **But** for MoE backbones, block-mode looping causes **expert-routing thrash** — *layer-mode* iteration is required | Retrofitting is **out of scope** (we retrain from scratch, per decision). Recorded here because the **MoE routing-thrash finding transfers to our trained loop**: our encoder has 8-expert top-2 MoE in every block. Since our loop sits in the decoder (no MoE), this is low risk — but the *same* rule must be respected if the encoder-side loop is ever attempted. |

### 1.2 The finding that makes this repo a good candidate

2604.21106 (iso-depth scaling laws) measures that recurrent depth **loses** to unique depth at
matched compute: φ = 0.46 for standard looped Transformers (one recurrence ≈ half a unique
block). But with **hyperconnections** (parallel residual lanes), **φ rises to 0.65** — a genuine
capacity gain — and "loop-level hyperconnections beat layer-level hyperconnections."

LPatchTST already has 2-stream mHC (Sinkhorn-mixed) residuals in every encoder block
(`core/glm53/nn/mhc.py`). That is a hyperconnection-like structure, so this repo sits in the
favorable regime rather than the unfavorable one. **This is the single strongest argument that
the experiment is worth running here.**

### 1.3 What the task actually is (and what "test-time compute" means here)

LPatchTST is a non-autoregressive encoder→decoder regressor: 512-bar window → 4 learnable query
tokens → cross-attention → 9-quantile head. There is no token stream to spend more of.

Therefore "test-time compute scaling" maps to: **more refinement iterations over a forecast**,
with per-bar depth allocation. The three papers that study recurrent depth *for forecasting*
(all read directly) agree on the shape:

- **2610.19552 (TTF)** — recurrent depth for forecasting: looped block takes a static
  conditioning (the encoded context) plus a dynamical state; loop count sampled from a
  log-normal-Poisson distribution during training; truncated BPTT; loop scaling improves forecast
  spectral error linearly with loop count.
- **2610.24826 (RFD)** — parameter-shared blockwise forecasting: **forward feedback** (feeding
  the previous stage's forecast into the next stage's context) is the decisive mechanism —
  removing it degraded all 12 paired-seed runs by 1.1%–80.2%; **stop-gradient** through the
  feedback changed little (≤0.8%); and reapplying the shared operator helps "by less than
  widening it" (≤0.72%) in controlled cells, with **width the stronger axis**.
- **2608.08675 (SCALER)** — coarse-to-fine fixed-step refinement for LLM-based time-series
  forecasting: refinement must be **anchored** to the coarse prediction to avoid drift.

Two of these three (RFD, SCALER) are *forecasting* papers and both point at the same
mechanism this plan uses: **iterate a shared refinement step over the forecast, re-injecting the
previous forecast, anchored so it cannot drift.** RFD's finding is the strongest single argument
for including feedback, and it is also the cheapest to implement.

### 1.4 The honest risk, stated up front

RFD's controlled cells say reapplying a shared operator helps **by less than widening it**
(≤0.72%), and 2604.21106 says looping loses at matched compute unless hyperconnections help
(they do here). Neither paper predicts a large win. 2608.18222 measured the strongest published
looped model (Huginn-3.5B) as **marginal**, not settling — extra depth gave limited benefit.

**So: this is a genuine experiment, not a known-good upgrade.** The plan is built to make it
*cheap to falsify* and to *measure the regime* rather than assume a win. Success criteria are
pre-registered in §7 and the outcome — win or lose — is written to the ledger either way.

---

## 2. Architecture (as decided)

**Loop site: decoder-side, prediction-space recurrence.** The 3-layer mHC/KDA encoder stays
fully non-recurrent and is computed **once**; the recurrence lives in the forecast-refinement
stage, over the 4 query tokens.

```
                 ┌──────────── ONE PASS, non-recurrent ────────────┐
features → stem → pos → [mHC expand → 3× GlmBlock (KDA+MoE) → mHC collapse] → enc_out (B,42,32)
                                                                              │
   query_embed (B,4,32) ──► z0                                           ▼
                                                                 Φ = enc_out
   ┌──────────── RECURRENT CORE (weight-tied, N iterations) ─────────────┐
   │ z ← z + (1/N)·DecoderBlock(z + Inject(Φ, z, prev_forecast), Φ)      │
   │ prev_forecast ← QuantileHead(z)                                    │
   └─────────────────────────────────────────────────────────────────────┘
   final forecast = QuantileHead(z_N)      # coda = head, non-recurrent
```

Design points and their justification:

| Element | Choice | Why (source) |
|---|---|---|
| Sandwich layout | prelude = encoder (once) · recurrent core = shared DecoderBlock · coda = QuantileHead (once) | 2610.23036: sandwich beats full-stack looping (8/10 evals); coda is what rescues under-unrolling. 2609.36636: non-recurrent output layers improve under-unrolling robustness. |
| Loop-μP 1/N branch scaling | scale **each of the 3 residual adds** in `DecoderLayer` by 1/N | 2606.18524: the shared block's increments are positively correlated → residual stream grows **linearly in N**; only 1/N keeps the forward pass stable *and* the updates order-one, with **N-independent LR**. Verified: base LR tuned at the smallest model stays best for N up to 8. |
| Depth factor L^{-1/2} | **not applied** | 2606.18524's depth factor applies to the *distinct-layer* stack; our distinct-layer count is unchanged (we add no new distinct layers), so m_L = 1 and the factor is 1.0. |
| Input injection | **channel-wise history-state**: inject relative differences of recent states, *not* the static initial state, and *not* dense | 2609.36636: Dense injection collapses (36.85→31.42 at 2× depth); history-state + timestep conditioning is the best low-cost pairing (37.30 at 3× depth). |
| Timestep conditioning | per-iteration learned scalar/vector conditioning on the loop index, **rescaled at inference** | 2609.36636: all timestep variants use rescaled time grids at inference; no variant dominates, so it is a config knob, not a belief. |
| Forward feedback | feed `prev_forecast` back into the next iteration | 2610.24826: removing forward feedback degraded all 12 paired-seed runs (1.1%–80.2%); stop-gradient through it changed little (≤0.8%) → implement feedback with a **detachable** gradient path. |
| Anchoring / drift control | blend the refined forecast toward the coarse (first-iteration) forecast by a fixed weight | 2608.08675: refinement drifts without an anchor to the coarse prediction. 2608.18222: drift regime ⇒ extra depth *hurts*. |
| Initial state | z0 = learnable query embedding (input-initialized, **not random**) | 2610.23036: random init gives no consistent advantage; z0 = e wins 6/10. |
| H/L carry streams | **none** | 2610.23036 controlled ablation: no consistent benefit, worst case −7.20. |

**Why the decoder and not the encoder (revisited):** the encoder's KDA attention is a
per-token recurrent scan over 42 tokens implemented as a Python loop
(`core/glm53/nn/kda.py:195-204`, chunkwise path off by default) — every extra encoder
iteration multiplies that sequential cost, and it is applied *before* the cross-attention that
produces the forecast. The decoder block is 4 tokens wide and cheap. This also makes the
Loop-μP 1/N rule land on `DecoderLayer`'s three explicit residual adds
(`core/model.py:244-251`) instead of on a Sinkhorn-mixed mHC delta.

**Per-sample halting at inference.** Because each bar's forecast is independent, depth can be
allocated per bar. The report's §3.3 and 2606.18206 (FPRM) both use a **fixed-point residual**
as the stopping rule; 2608.18222 gives the concrete form: relative change of the state,
`||z_t − z_{t-1}|| / (||z_{t-1}|| + ε)`, plus a **damping/patience** schedule so the
residual shrinks rather than oscillates. We use a per-sample residual on the *forecast* (the
thing we care about) with a hard cap of N_max, and measure the achieved depth distribution.

---

## 3. Files to change

| File | Change |
|---|---|
| `core/config.py` | New `LOOP_*` block (see §4). All default to **off** so the existing pipeline is bit-identical until the flag is set. |
| `core/model.py` | `DecoderLayer.forward`: add optional `res_scale: float = 1.0` applied to each of the 3 residual adds; add `prev_forecast` input to the block's cross-attention path. New `LoopController` class owning: injection, timestep conditioning, feedback, anchoring, per-sample halting, residual bookkeeping. `PatchTST.forward`: when `LOOP_ENABLED`, run the encoder once, then the recurrent core; expose `forward(..., return_depth_info=False)` to also return the per-sample depth used. |
| `core/loss.py` | New `loop_fixed_point_loss(...)`: penalize the terminal relative change of the forecast across the last two iterations (the 2608.18222 terminal fixed-point objective). Gated by `LOOP_FIXED_POINT_COEF` (default 0.0 = off for the first run, so the first run isolates the architecture). |
| `core/train.py` | (a) `_build_model`: pass loop config. (b) Sample N per sample per step from a log-normal-Poisson (2605.23872 / 2610.19552) over `[1, N_max]`. (c) Training loop: pass sampled N, add the fixed-point term to the batch loss. (d) `_validate_checkpoint` already strict-loads — **looped checkpoints will not validate against the old ones; this is expected and is why we retrain from scratch.** |
| `core/evaluate.py` | `run_inference`: support an explicit loop count and per-sample halting; record the mean/median achieved depth so the backtest can be reported with the compute actually spent. `tune_policy_on_val` and the backtest are otherwise unchanged. |
| `core/inference.py` | Same loop-count plumbing for the live path; default to the training-time N so live behaviour matches the backtest. |
| `tests/test_architecture_swap.py` | New tests (see §6). |
| `docs/research_ledger.md` | Append Run 04 entry with the pre-registered criteria from §7. |
| `scripts/smoke_full.py` | Add a loop-enabled smoke path. |

**Not changed:** the 3-layer mHC/KDA encoder, the quantile head, the loss weighting
(PINBALL_WEIGHT / V9_MEDIAN_WEIGHT), the ORBIT stream, the walk-forward splits, the policy
grid search, the backtest. The loop is strictly additive at the forecast-refinement stage.

---

## 4. Configuration surface (`core/config.py`)

```
LOOP_ENABLED           = False   # master switch; off ⇒ identical to today
LOOP_SITE              = "decoder"   # "decoder" | "encoder" (encoder reserved; see §9)
LOOP_N_MIN             = 1
LOOP_N_MAX             = 4
LOOP_N_SAMPLE_MU       = 1.5    # log-normal-Poisson mean, per 2605.23872/2610.19552
LOOP_N_SAMPLE_SIGMA    = 0.5
LOOP_RES_SCALE         = "1_over_n"  # Loop-μP branch multiplier (2606.18524)
LOOP_INJECTION         = "history_state"  # "history_state" | "channel_wise" | "none"
LOOP_HISTORY_W         = 2      # history window, per 2609.36636
LOOP_TIMESTEP_COND     = True   # loop-index conditioning, rescaled at inference
LOOP_FEEDBACK          = True   # forward feedback of prev forecast (2608.24826)
LOOP_FEEDBACK_DETACH   = True   # stop-grad through feedback path (≤0.8% effect, 2608.24826)
LOOP_ANCHOR_WEIGHT     = 0.0    # blend toward coarse forecast (2608.08675); 0 = off
LOOP_FIXED_POINT_COEF  = 0.0    # terminal fixed-point penalty (2608.18222)
LOOP_HALT              = True   # per-sample early exit at inference
LOOP_HALT_TOL          = 1e-3   # relative forecast change to count as converged
LOOP_HALT_PATIENCE     = 2      # consecutive converged steps before halting
LOOP_HALT_MAX          = 4      # hard cap = LOOP_N_MAX
```

---

## 5. Training procedure (full pipeline, from scratch — as decided)

1. **Pretrain.** ORBIT stream, `ORBIT_TOTAL_STEPS = 20000`, batch 128/GPU × 2 GPUs, LR 3e-5
   (unchanged — Loop-μP's whole point is that LR does **not** need retuning per N), cosine
   schedule, AMP, grad-clip 5.0. Each step samples N per sample.
2. **Finetune.** Walk-forward, `N_FOLDS` folds, LR 5e-6 (full) / 1e-5 (head), as today.
3. **Evaluate.** Policy grid search on val → backtest on test. Report PF, net return, win rate,
   std-dev band, false-signal rate, **and mean/median achieved depth**.

**Why the LR is not re-tuned:** 2606.18524 proves the base LR tuned at the smallest model stays
best across N ∈ {1,2,4,8} under Loop-μP; the alternatives (1, N^{-1/2}, N^{-3/2}) all shift the
optimal LR with N. This is why the plan keeps `PRETRAIN_LR`/`FINETUNE_*_LR` untouched — a
deliberate, testable claim.

**Sampling N during training:** log-normal-Poisson over [1, N_max] (2605.23872 §3.2, 2610.19552
§3.2). This is what makes one checkpoint usable at many depths at inference, and it is the
precondition for per-sample halting to be meaningful.

**Fixed-point term.** Off (coef 0.0) for the first run so the architecture is isolated; §9
specifies the follow-up arm that turns it on.

---

## 6. Validation plan

### 6.1 Unit tests (`tests/test_architecture_swap.py`, pytest, matching existing style)

- `test_loop_shapes_and_dtype` — output shape (B, 9) with quantile head; dtypes match the
  non-looped path under AMP.
- `test_loop_disabled_is_identical` — with `LOOP_ENABLED = False`, `forward()` output is
  bit-identical to the current model. **This is the regression guard for the whole change.**
- `test_res_scale_applies_to_all_three_adds` — a hook/counter confirms the 1/N multiplier hits
  all three residual adds in `DecoderLayer`, and that the multiplier equals 1/N.
- `test_loop_1_over_n_stability` — with N=4 the residual-stream norm of the decoder state stays
  within a constant factor of N=1 (the Loop-μP forward-stability claim, 2606.18524 Fig. 2c).
- `test_loop_1_equals_baseline_shape` — N=1 looped forward produces the same *shape* and a
  numerically close output (weights differ, so compare statistics, not values).
- `test_per_sample_halting_masks_correctly` — with a synthetic forced-convergence case, halted
  samples keep their early forecast while non-halted samples continue; assert the returned
  depth vector.
- `test_feedback_detach_blocks_gradient` — with `LOOP_FEEDBACK_DETACH = True`, the gradient
  does not flow into the feedback path; with it False, it does.
- `test_history_injection_uses_differences` — the injection input is a *difference* of states,
  not the initial state (guards against regressing to the Dense-collapse failure mode).

### 6.2 Smoke (`scripts/smoke_full.py`)

Add a loop-enabled path: forward + backward at N ∈ {1,2,4}, report params, loss, and step
time; assert no NaN/Inf in the loss and that grad norms are finite. **Compare against the
same smoke without the loop** to confirm the loop does not destabilize.

### 6.3 Integration

- `core/evaluate.py::run_inference` returns achieved depth alongside predictions; the backtest
  report includes it.
- `core/inference.py` live path defaults to the training-time N.

### 6.4 Measurement (the "leave no stone unturned" part) — `scripts/loop_regime_probe.py`

A standalone probe on the trained checkpoint that reports, per N ∈ {1,2,4,8}:

- val loss and **per-bar** forecast change ‖Δforecast‖ between consecutive iterations;
- the **regime classification** of 2608.18222: settling (updates decay, answer converges),
  marginal, or **drift** (updates grow ⇒ extra depth will hurt);
- the **accuracy-vs-depth curve** — the R1 criterion ("extrapolation by iteration");
- the **answer-convergence** criterion (R4) — fraction of bars whose forecast stops moving;
- and the paired statistical test (2605.23872 uses paired seed runs) of depth-N vs depth-1 on the
  *same* weights, which isolates the depth effect from seed noise.

This probe is what makes the result interpretable whether it is positive or negative, and it is
cheap (no training).

---

## 7. Success criteria (pre-registered, per the repo's ledger discipline)

**Primary (business metric, must move):** test-fold **profit factor ≥ 1.0** and net return
> 0, versus the Run-01 baseline (PF 0.771, net −0.0155). A depth curve that is *flat* in PF
does not count as a win even if val loss improves — the repo's own history (Run 02) shows
val-loss improvements that did not translate.

**Secondary (mechanism, must hold):** accuracy-or-PF **monotonically non-decreasing in N** over
N ∈ {1,2,4} on the val fold, i.e. the model actually uses the extra iterations. If the regime
probe says **drift**, that is a negative result and the architecture is wrong as specified.

**Efficiency:** mean achieved depth under per-sample halting < N_max, with PF at the halted
allocation ≥ PF at fixed N_max. (This is the "adaptive compute" payoff, from 2608.08675/2610.19552.)

**Falsification triggers (any ⇒ stop and record PIVOT/REVERT in the ledger):**
- regime = drift at N=4;
- PF degrades vs baseline at every N;
- achieved depth collapses to ~1 for nearly all bars (halting is vacuous);
- the smoke test shows loss/grad-norm divergence.

Outcomes are recorded in `docs/research_ledger.md` as **Run 04**, with Δ Code / Outcome / Verdict
in the existing format, whether positive or negative.

---

## 8. Execution order

1. Config block + `DecoderLayer.res_scale` + `LoopController` + `PatchTST.forward` loop path.
2. Unit tests (§6.1) — especially `test_loop_disabled_is_identical`.
3. Smoke path + step-time/param comparison (§6.2).
4. Train: full ORBIT pretrain → walk-forward finetune (§5).
5. Evaluate + policy grid + backtest, reporting achieved depth.
6. Regime probe (§6.4) over the trained checkpoint.
7. Ledger entry Run 04 with pre-registered criteria and the observed outcome.
8. Write the run's result into `docs/research_ledger.md` and the summary in the final report.

---

## 9. Deferred / follow-up (explicitly out of scope for this plan)

- **Encoder-side loop** (`LOOP_SITE = "encoder"`): the config key is reserved, but the encoder
  loop is *not* implemented in this plan. If the decoder loop shows the mechanism works, the
  encoder loop becomes interesting **because mHC is a hyperconnection** (φ 0.46→0.65,
  2604.21106) — and it must obey 2605.23872's **layer-mode** rule to avoid MoE routing thrash
  (our encoder has 8-expert top-2 MoE per block). Cost is the blocker: it re-enters the 512-step
  KDA Python scan per iteration.
- **Turning on `LOOP_FIXED_POINT_COEF > 0`** and `LOOP_ANCHOR_WEIGHT > 0`: second arm, only after
  the first run's regime probe says *marginal* or *drift* (2608.18222's fixed-point objective is
  the intervention for exactly that regime).
- **Width-vs-depth control arm** (RFD's "width is the stronger axis"): a matched-compute
  wider-model control. The user selected "test-time compute scaling only, skip the
  compute-matched control", so this is explicitly *not* in this plan — recorded as a known
  limitation of the conclusion, and as the first thing to add if the result is positive.
- **Multi-seed replication**: one seed for Run 04; the paired-seed protocol (2605.23872) is
  specified in §6.4 for the depth comparison on identical weights, which is cheaper than
  retraining seeds.
- **Loop Dropout** (LoRA-specific) and **Relaxed Recursive conversion** (LoRA-escape): not
  applicable — no LoRA here, and we retrain from scratch rather than convert.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Loop is a net loss (iso-depth law, 2604.21106; RFD's width>depth) | Pre-registered falsification triggers (§7); regime probe before claiming anything; width-control arm recorded as the first follow-up. |
| Knowledge-task degradation from recurrence (2609.36636) | Channel-wise history-state injection, not Dense; non-recurrent coda; measure per-asset, not just aggregate. |
| Drift / overthinking at higher N (2608.18222; 2605.23872) | Anchoring + fixed-point objective (off in run 1, specified for arm 2); hard depth cap; regime probe. |
| Feedback path destabilizes training | Stop-gradient through feedback by default (2608.24826: ≤0.8% effect); residual scale 1/N. |
| Loop-μP 1/N mis-specified for this block | Applied to the 3 explicit residual adds of `DecoderLayer`, where it is unambiguous; unit-tested (the mHC-delta ambiguity is avoided by construction). |
| Checkpoint incompatibility (strict load) | Expected — we retrain from scratch. Do not overwrite `models/pretrain_best.pth` / `models/best_model_lpatchtst.pth`; write looped checkpoints to new paths so the Run-01 baseline stays loadable for comparison. |
| Compute blow-up from depth | Decoder loop is 4 tokens wide (cheap); N_max = 4; KDA scan is not re-entered. |
| DDP divergence from per-sample N | Sample N per sample (not per rank) with a rank-independent seed so all ranks see the same distribution; verify with the smoke test on 2 GPUs. |

---

## 11. Primary sources consulted (all read directly via alphaXiv)

| ID | Title / short name | Used for |
|---|---|---|
| 2502.05171 | Recurrent Depth / Huginn | sandwich layout; input injection; H/L carry streams |
| 2606.18524 | Loop-μP | 1/N branch scaling; N-independent LR; depth factor; stability to N=8 |
| 2606.18206 | FPRM | fixed-point halting; residual scaling; input mixing; damped/patience schedule |
| 2609.36636 | What Makes Recurrence Effective | knowledge-vs-reasoning; Dense-injection collapse; history-state + timestep conditioning; coda |
| 2610.23036 | Towards Looped Models Done Right | H/L ablation (no consistent benefit); random init (no advantage); z0 = e; sandwich > full-stack; MoE routing |
| 2604.21106 | Iso-depth scaling laws | φ = 0.46 → 0.65 with hyperconnections; matched-compute framing; TBPTT lowers φ |
| 2605.23872 | Training-Free Looped Transformers | naive re-application collapse; damped Euler; MoE routing thrash → layer-mode; depth-fraction rule |
| 2608.18222 | Think Shallow, Solve Deep | settle/marginal/drift regimes; terminal fixed-point objective; R1–R4 criteria; overthinking |
| 2609.01343 | SMELT | middle-half looping; 1/r residual scaling; matched-budget |
| 2610.19552 | TTF (recurrent depth for forecasting) | prediction-space recurrence; log-normal-Poisson loop sampling; TBPTT; loop scaling |
| 2610.24826 | RFD (parameter-shared blockwise forecasting) | forward feedback decisive; stop-grad; width>depth caveat |
| 2608.08675 | SCALER (test-time scaling for TS forecasting) | coarse-to-fine refinement; drift/anchoring |
| 2609.35748 | TaH2 | adaptive iteration decider (background) |
