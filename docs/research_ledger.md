### Run 00: Baseline
- **Δ Code:** N/A (Initial baseline).
- **Outcome:** PF: 0.289; Net Ret: -25.78%; Win Rate: 26.0%; Test Std Dev: 0.685 (Target: 0.400).
- **Verdict:** PIVOT.

## 2026-05-30 10:00
### Run 01: Reward & Loss Tuning
- **Δ Code:** `loss.py`: Quantiles 0.40/0.60; `dir_reward`: magnitude gate added; `spread_reward`: real_signal threshold 0.10; `global_std_floor`: 0.35 -> 0.20.
- **Outcome:** Val Std: 0.25 (Target: 0.31); Test Std: 0.16 (Target: 0.40); Net Return: -0.0155; Profit Factor: 0.771; Win Rate: 38.9%.
- **Verdict:** KEEP.

## 2026-05-30 14:30
### Run 02: Per-Fold Bias Reset
- **Δ Code:** `train.py`: `model.head` weights $\rightarrow$ `normal_(0, 0.01)`, bias $\rightarrow$ `zero_()`.
- **Outcome:** Only Fold 1 saved; Val Loss $\uparrow$ in subsequent folds.
- **Verdict:** REVERT.

## 2026-12-23
### Run 03: Full Pipeline Rebuild (v3 Stationary Features + H=13 + Compact LPatchTST)
- **Δ Code:** Removed stale checkpoints (`pretrain_best.pth`, `best_model_lpatchtst.pth`, `model.safetensors`, old `best_policy.json`). Replaced the broken target (`h=96`, `ATR_PERIOD=1`, 0.30% cost, 62.5% zero-atom median collapse), feature mismatch (13 vs 9 cols), and unmasked causal GLM-KDA-MoE-mHC encoder with:
  - `core/features.py`: 37 strictly causal, scale-invariant OHLC+calendar features (zero raw prices, zero volume, regular session `09:15–15:15`) + dense vol-normalized forward returns at `H=[4,13,26,52]` (`open[t+1] -> open[t+1+H]`).
  - `core/model.py`: compact right-aligned `LPatchTST` (`35,364` params, `stem_dim=16`, `d_model=32`, `n_layers=2`, masked bidirectional SDPA, SwiGLU, attention pooling + last-bar/linear skip, multi-task `mu/log_std/dir_logit`).
  - `core/loss.py`: `MultiTaskForecastLoss` (SmoothL1 + mild batch-IC + direction BCE + detached-`mu` Gaussian NLL).
  - `core/data_loader.py`, `core/backtest_engine.py`, `core/train.py`, `core/evaluate.py`, `core/inference.py`: unified self-contained bundle (`models/lpatchtst_bundle.pt`), purged calendar splits (`Train<=2022-12-15`, `Val=2023-01-01..2024-12-15`, `Test>=2025-01-01`), symmetric L/S policy tuning on Val only, realistic 4 bps cost default + sensitivity grid.
- **8-Year Expanding Walk-Forward (2019–2026, 19 assets, net 4 bps, 11:15 rebalance):**
  - `Ridge`: AnnRet `+18.82%`, Sharpe `+1.30`, MDD `-21.0%`
  - `HGB`: AnnRet `+16.59%`, Sharpe `+1.26`, MDD `-13.2%`
  - `Buy&Hold`: AnnRet `+12.61%`, Sharpe `+0.74`, MDD `-41.1%`
- **CPU Smoke Run (`--smoke`, `train_stride=13`, 1 seed, 6 epochs) Held-Out Test (`2025-01-01+`, 4 bps):**
  - `LPatchTST` (raw sign): IC `+0.0827`, RankIC `+0.0861`, Sharpe `+0.87`, AnnRet `+10.32%`, MDD `-9.1%` (19/19 assets positive IC)
  - `Ridge`: IC `+0.0907`, RankIC `+0.0858`, Sharpe `+0.83`, AnnRet `+8.42%`, MDD `-8.8%`
  - `HGB`: IC `+0.1068`, RankIC `+0.1036`, Sharpe `+2.10`, AnnRet `+23.15%`, MDD `-4.7%`
  - `Blend (0.2 LPatchTST + 0.8 HGB)`: IC `+0.1082`, RankIC `+0.1050`, Sharpe `+2.03`, AnnRet `+23.27%`, MDD `-6.4%`
  - `Buy&Hold`: Sharpe `-0.47`, AnnRet `-7.34%`
- **Verdict:** KEEP (ready for full Kaggle GPU run: `python core/train.py`).

## 2026-12-23
### Run 04: Full Kaggle GPU Run (Compact Gated LPatchTST, 38,820 params, 3 seeds, `lr=4e-5`)
- **Δ Code:** GPU-resident tensor gather (`_pack_assets_on_device`), 2 evals/epoch, `BATCH_SIZE=512`, `LEARNING_RATE=4e-5`, `WEIGHT_DECAY=0.30`, `DROPOUT=0.45`, `DROP_PATH=0.20`, `FEAT_DROP=0.10`, `PATCH_DROP=0.10`, `FEATURE_NOISE_STD=0.15`, `EMA_DECAY=0.997`, `LOSS_IC_WEIGHT=0.05`, gated 2-layer current-bar MLP fused with patch sequence.
- **Per-Seed Convergence (`VAL = 2023-01-01..2024-12-15`):**
  - `seed=42`: `best_ep=9.0`, `best_val_IC=+0.0906`, `last_loss=0.7157`
  - `seed=43`: `best_ep=8.0`, `best_val_IC=+0.0933`, `last_loss=0.7133`
  - `seed=44`: `best_ep=8.0`, `best_val_IC=+0.0876`, `last_loss=0.7164`
  - Ensemble: `VAL IC=+0.0953`, `VAL Sharpe=+2.55` (`continuous, db=0.0, demean=False`)
- **Held-Out Test (`2025-01-01+`, 4 bps, `rebal=11:15`):**
  - `LPatchTST`: IC `+0.1414`, RankIC `+0.1494`, Sharpe `+3.01`, Sortino `+3.50`, AnnRet `+29.17%`, AnnVol `9.68%`, MDD `-5.70%`, Turn `0.309` (19/19 assets positive IC & Sharpe; `NIFTY 50`: IC `+0.1442`, Sharpe `+2.40`)
  - `LPatch(raw)`: Sharpe `+3.02`, Sortino `+3.35`, AnnRet `+34.34%`, MDD `-7.44%`, Turn `0.363`
  - `Blend (0.4 LPatchTST + 0.6 HGB)`: IC `+0.1315`, RankIC `+0.1321`, Sharpe `+2.58`, AnnRet `+29.40%`, MDD `-5.52%`
  - `HGB`: IC `+0.1068`, RankIC `+0.1036`, Sharpe `+2.10`, AnnRet `+23.15%`, MDD `-4.72%`
  - `Ridge`: IC `+0.0907`, RankIC `+0.0858`, Sharpe `+0.83`, AnnRet `+8.42%`, MDD `-8.76%`
  - `Buy&Hold`: Sharpe `-0.47`, AnnRet `-7.34%`
  - Cost sensitivity (`LPatchTST`): `0bp +3.33 | 4bp +3.01 | 8bp +2.69 | 15bp +2.13 | 30bp +0.93`
  - Multi-horizon IC (`LPatchTST`): `H=4 +0.0914 | H=13 +0.1414 | H=26 +0.1128 | H=52 +0.0292`
- **Kaggle 8-Yr WFV (`2019–2026`, baselines):** `Ridge` `+18.86%` / Sh `+1.22` / MDD `-21.9%`; `HGB` `+15.20%` / Sh `+1.07` / MDD `-20.9%`; `Buy&Hold` `+11.55%` / Sh `+0.64` / MDD `-43.2%`.
- **Run 04 Stress Test (`2025-01-01+`, 4 bps):**
  - Rebalance slots (`10:15..14:15`): ALL 9/9 positive, Sharpe `+2.24` to `+4.26`; 5-slot staggered book: Sharpe `+3.17`, AnnRet `+25.34%`, MDD `-3.0%` (BH `-0.52`).
  - Year/quarter: `2025` `+31.65%` / Sh `+3.26` (BH `+4.71%`); `2026` `+8.65%` / Sh `+2.59` (BH `-12.72%`). All 5 full quarters positive and beat BH.
  - Alpha/beta: raw AnnAlpha `+31.45%`, Beta `+0.308`, `t=+4.12` (`p<0.0001`); demeaned (`L=42%`) Sh `+3.88`, AnnAlpha `+33.98%`, Beta `-0.164`, `t=+4.31`. Gross legs: Long `+18.69%/yr`, Short `+13.61%/yr`.
  - Liquid futures subset (`NIFTY 50`, `BANK`, `FIN SERVICE`, `IT`): 4 bps Sh `+2.22`, AnnRet `+21.93%`, MDD `-5.3%` (still `+0.20` at 30 bps).
  - Per-seed raw-sign Sh: `42: +3.01` | `43: +2.54` | `44: +2.86`.
  - Incremental OLS vs Ridge/HGB: `LPatchTST coef=+0.1979 (t=+27.35)`, `HGB +0.0479 (t=+7.49)`, `Ridge -0.0747 (t=-10.15)`.
- **Zero-Peek 8-Year Expanding WFV-NN (`2019–2026`, 1 seed, fixed 9 epochs, `lr=4e-5`, 4 bps):**
  - Per-year IC (`LP` / `R`) & Sh (`LP(sign)` / `LP(cont)` / `R` / `BH`):
    - `2019`: IC `+0.0456 / +0.0549` | Sh `+0.55 / +0.69 / +0.53 / +0.27`
    - `2020`: IC `+0.0571 / +0.0770` | Sh `+0.53 / +0.29 / +0.73 / +0.51`
    - `2021`: IC `-0.0023 / +0.0717` | Sh `+0.51 / +0.53 / +1.78 / +1.71`
    - `2022`: IC `+0.0949 / +0.1028` | Sh `+1.55 / +1.57 / +1.17 / +0.26`
    - `2023`: IC `+0.1382 / +0.1088` | Sh `+5.19 / +5.36 / +3.52 / +2.75`
    - `2024`: IC `+0.0138 / +0.0322` | Sh `+0.43 / +0.29 / +0.81 / +1.08`
    - `2025`: IC `+0.0932 / +0.0933` | Sh `+2.02 / +2.10 / +1.61 / +0.33`
    - `2026`: IC `+0.0521 / +0.0391` | Sh `-0.01 / +0.35 / +0.24 / -2.67`
  - **TOTAL (2019–2026):** `LP(sign)` `+15.74%` / Sh `+1.03` / MDD `-31.1%`; `LP(cont)` `+13.63%` / Sh `+1.01` / MDD `-27.4%`; `Ridge` `+17.36%` / Sh `+1.10` / MDD `-27.3%`; `Buy&Hold` `+11.55%` / Sh `+0.64` / MDD `-43.2%`.
- **Verdict:** **VALIDATED** — honest long-run Sharpe expectation for current single-asset OHLC features is **`~1.0–1.2`** (not Run 04's `+3.0`, which benefited from `<=2022` balanced regime training + 3-seed ensembling). Adding `2023–2024` bull data diluted `2026` short-side performance for both `LPatchTST` and `Ridge`. Next high-ROI levers: (1) 3-model ensemble + vol-targeting, (2) cross-sectional/market-breadth features, (3) rolling/regime-balanced training window, (4) paper trading.

## 2026-12-23
### Run 05: Phase 1 + Phase 2 Specialists & Meta-Blender Zero-Peek 8-Yr WFV (`2019–2026`, 4 bps, `11:15`)
- **Δ Code:** Added isolated `core/specialists/` (`extra_features.py`: +17 strictly causal XS/breadth + CUSUM/drawdown features `37 → 54`, bit-exact causality verified; `tabular_models.py`: `Ridge`, `Huber`, `ElasticNet`, `HGB_d3`, `HGB_d5`, `TabM_lite` K=8 BatchEnsemble MLP; `jump_model.py`: causal 3-state Statistical Jump Model; `benchmark_wfv.py`: 8-year zero-peek referee). Saved `results/specialists_wfv.json`.
- **Feature Ablation (`v3_base_37f` vs `v4_xs_cpd_54f`, net 4 bps, 2019–2026):**
  - `v3_base_37f`: `Ridge` IC `+0.0715` / Sh `+1.10` / MDD `-27.3%` (`VT12 +1.34 / -21.2%`); `HGB_d3` IC `+0.0830` / Sh `+0.82` / MDD `-33.8%` (`VT12 +1.05 / -25.4%`); `TabM_lite` IC `+0.0583` / Sh `+0.98` / MDD `-27.4%` (`VT12 +1.32 / -17.2%`).
  - `v4_xs_cpd_54f`: `Ridge` IC `+0.0721` / Sh **`+1.16`** / MDD **`-24.2%`** (`VT12 +1.36 / -19.0%`); `Huber` `+0.0578` / `+1.02` (`VT12 +1.30`); `ElasticNet` `+0.0629` / `+0.82` (`VT12 +1.18`); `HGB_d3` `+0.0774` / `+0.49` (but `2026 IC=+0.160`); `HGB_d5` `+0.0750` / `+0.29` (but `2026 IC=+0.162, Sh=+2.07`); `TabM_lite` `+0.0624` / `+0.74` (but `2026 IC=+0.190, Sh=+1.01`).
  - `Buy&Hold`: `+11.55%` / Sh `+0.64` / MDD `-43.2%`.
- **Causal Meta-Blenders (`v4_xs_cpd_54f`, 11:15, 4 bps):**
  - `EW Core (4)`: **IC `+0.1042`**, Sh `+0.96`, **`VT12 Sh +1.49` (`-24.8%`)**
  - `Equal-Weight (All)`: IC `+0.0994`, Sh `+1.04`, **`VT12 Sh +1.49` (`-23.6%`)**
  - `Rolling-IC 60d / 120d`: IC `+0.0972 / +0.0961`, `VT12 Sh +1.46 / +1.44`
  - `JumpModel-3S (shrunk)`: IC `+0.0982`, `VT12 Sh +1.44`
- **Orthogonality & Incremental OLS (`v4_xs_cpd_54f`):** `corr(Ridge, TabM_lite) = +0.362`; `t-stats`: `Ridge +20.09`, **`TabM_lite +15.01`**, `HGB_d5 +6.43`, `HGB_d3 +6.12`, `Huber -0.68`, `ElasticNet -5.32`.
- **Verdict:** **KEEP** `Ridge (v4)`, `TabM_lite`, `HGB`, and **causal 20-day Volatility Targeting (`+0.20` to `+0.53` Sharpe across every model)**. **DROP** `Huber` & `ElasticNet` (redundant). Keep **Equal-Weight** combiner (beat Rolling-IC & JumpModel-3S). Note: give trees/MLPs `v3` when train history is short (`<2022`), or `v4` only with sufficient multi-regime history (`2024–2026`). Ready for **Phase 3 Kaggle GPU** (`CatBoost`, `LightGBM`, `MASTER`-lite, `Momentum-TCN`, constrained `TimeMixer`-lite + `LPatchTST`).
