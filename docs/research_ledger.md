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

## 2026-12-23
### Run 06: Phase 3 Full Kaggle GPU Zero-Peek 8-Yr WFV (`2019–2026`, 4 bps, `11:15`, `stride=1`)
- **Δ Code:** `core/specialists/run_phase3_wfv.py --seq-stride 1 --train-final` (Cell 11 of `kaggle_train.ipynb`). Installed `catboost` & `lightgbm`. Runtime: `6,454.6s` (~107.6 min) for 8-yr WFV.
- **8-Year OOF Summary (`2019–2026`, net 4 bps, `11:15`):**
  - `Ridge_v4`: IC `+0.0721` | `+18.36%` | Sh `+1.16` | MDD `-24.2%` | **`VT12 +1.36 / -19.0%`**
  - `TabM_v3`: IC `+0.0554` | `+13.57%` | Sh `+0.93` | MDD `-25.5%` | **`VT12 +1.30 / -15.3%`** *(lowest MDD)*
  - `TabM_v4`: IC `+0.0575` | `+10.02%` | Sh `+0.70` | MDD `-34.2%` | `VT12 +1.15 / -24.0%`
  - `HGB_v3`: IC `+0.0830` | `+11.78%` | Sh `+0.82` | MDD `-33.8%` | `VT12 +1.05 / -25.4%`
  - `catboost_v3`: IC `+0.0790` | `+10.26%` | Sh `+0.72` | MDD `-34.3%` | `VT12 +0.98 / -22.3%`
  - `catboost_v4`: IC `+0.0800` | `+10.10%` | Sh `+0.67` | MDD `-37.4%` | `VT12 +0.92 / -24.5%` *(2022 `+2.06`, 2025 `+3.08`, 2026 IC `+0.213` / Sh `+2.58`)*
  - `lightgbm_v3`: IC `+0.0759` | `+9.73%` | Sh `+0.68` | MDD `-37.1%` | `VT12 +1.04 / -24.1%`
  - `lightgbm_v4`: IC `+0.0732` | `+7.91%` | Sh `+0.53` | MDD `-39.9%` | `VT12 +0.74 / -31.8%`
  - `MASTER_lite`: IC `+0.0737` | `+12.93%` | Sh `+0.76` | MDD `-38.9%` | `VT12 +1.07 / -26.0%` *(2019 `+2.21`, 2025 IC `+0.170` / `+2.60`, 2026 IC `+0.206`)*
  - `MomentumTCN`: IC `+0.0538` | `+11.65%` | Sh `+0.77` | MDD `-29.8%` | **`VT12 +1.36 / -18.9%`**
  - `TimeMixer_lite`: IC `+0.0372` | `+8.73%` | Sh `+0.62` | MDD `-31.5%` | `VT12 +1.03 / -21.9%` *(2024 winner `+1.68`)*
  - `Buy&Hold`: `+11.55%` | Sh `+0.64` | MDD `-43.2%`
- **Causal Equal-Weight Ensembles:**
  - **`EW Orthogonal Desk (6)`** (`Ridge_v4`, `TabM_v3`, `catboost_v3`, `MASTER_lite`, `MomentumTCN`, `TimeMixer_lite`): **IC `+0.0981`**, `+17.14%`, Raw Sh `+1.11` (`-32.0%`), **`VT12 Sh +1.66` (`MDD -20.6%`)**
  - `EW ALL (11)`: IC `+0.1013`, `+15.60%`, Sh `+1.02` (`-30.5%`), `VT12 Sh +1.52 (-20.1%)`
  - `EW New Neural Trio (3)`: IC `+0.0767`, `+14.65%`, Sh `+0.94`, `VT12 Sh +1.45 (-22.8%)`
- **Incremental OLS `t-stats` & Correlations:** `MASTER_lite +18.74` (`corr=0.429` w/ Ridge), `HGB_v3 +13.46`, `Ridge_v4 +11.41`, `catboost_v4 +11.01`, `catboost_v3 +5.60`, `TimeMixer_lite +5.14` (`corr=0.198` w/ Ridge!), `MomentumTCN -2.77`, `TabM_v3 -7.65`, `TabM_v4 -0.09`, `lightgbm_v3 -8.32` (`corr=0.954` w/ `HGB_v3`), `lightgbm_v4 -7.98` (`corr=0.875` w/ `catboost_v4`).
- **Verdict:** **VALIDATED BREAKTHROUGH.** True architectural orthogonality lifted 8-yr zero-peek **`VT12` Sharpe from `+1.36` (best single) to `+1.66`** (and MDD `-43.2% → -20.6%`), **before even adding `LPatchTST`**. **KEEP** `Ridge_v4`, `TabM_v3`, **`TabM_v4` (blend 50/50 w/ `v3` in TabM slot — beat `v3` in 2023/2024/2026 once multi-regime history existed)**, **`catboost_v4` (won 2022/2025/2026!)**, `HGB_v3`, `MASTER_lite`, `MomentumTCN`, `TimeMixer_lite` (+ Run 04 `LPatchTST`). **DROP** `lightgbm_v3/v4` (duplicates of `HGB_v3`/`catboost_v4`, `corr=0.954`/`0.875`). Let `--train-final` finish, download `phase3_specialists.zip`, and test on unseen Aug–Dec 2026 before wiring into `paper_trader/`.

## 2026-12-23
### Run 07: Unseen Aug–Dec 2026 Live TradingView Out-of-Time (Deduped 2 Unique Indices, `5.7 bps` RT)
- **Data Integrity Catch:** MD5 check revealed `NSE_BANKNIFTY_30m.csv`, `NSE_CNXFINANCE_30m.csv`, and `NSE_CNXIT_30m.csv` were byte-identical duplicates of `NSE_DLY_NIFTY_30m.csv` (`70197858...`) due to TradingView `setSymbol` lag (fixed in `tv_eval/tv_bridge.py`). Honest evaluation run strictly on the **2 unique indices**: `NIFTY 50` + `MIDCPNIFTY` (`96` days, `11:15` exact next-day open fill, `5.7 bps` RT, training ended `2026-04-08`).
- **Results (raw, un-demeaned):** `TabM_v4` **`+17.17% / Sh +4.13 / VT12 +4.19`** (`IC N50=+0.155, MID=+0.329`); `MomentumTCN` **`+11.84% / Sh +2.97 / MDD -2.1%`** (`+0.169/+0.303`); `MASTER_lite` `+8.71% / +1.99` (`+0.086/+0.261`); `LPatchTST` `+8.80% / +1.98` (`+0.137/+0.166`); `Ridge_v4` `+8.52% / +1.89` (`+0.158/+0.081`); `TabM_v3` `+6.91% / +1.68` (`VT12 +1.99`); `hgb_v3` `+5.24% / +1.30`; `TimeMixer_lite` `+4.54% / +1.23`; `catboost_v3` `+3.71% / +0.98`; `catboost_v4` `-2.43% / -0.59` (`IC +0.085/+0.099`). `Buy&Hold (50/50)`: `-0.75% / Sh -0.16 / MDD -11.0%`.
- **7-Family-Slot Desk (equal-weight across `Linear`, `Tree[cb_v4+hgb_v3]`, `TabM[v3+v4]`, `CrossSec`, `TurningPt`, `MultiScale`, `PatchSeq`):**
  - `Desk-7 (raw-z)`: `IC N50=+0.170, MID=+0.257` | `Cum=+13.44%`, `Sh=+3.35`, `MDD=-2.7%`, `L=78%`, `VT12=+3.30`
  - **`Desk-7 (causal May–Jul 2026 demeaned)`**: **`IC N50=+0.170, MID=+0.257` | `Cum=+16.17%`, `Sh=+3.68`, `MDD=-3.8%`, `L=50%`, `VT12=+3.79`**
- **Verdict:** **DEPLOYED TO `paper_trader/`** (`specialist_desk_worker.py`, MD5-deduplicated peer files, causal 60d demeaning + `VT12` sizing readout, keeping `Kronos` & blind `Gemini Helium` intact). Note: long-run expectation remains 8-year WFV `VT12 Sh ~1.6–1.8` (not the 96-day `+3.79`). Re-fetch `BANKNIFTY`, `CNXFINANCE`, and `CNXIT` now that `tv_bridge.py` verifies symbol switching!

## 2026-12-23
### Run 08: True 5-Index Unique Unseen Aug–Dec 2026 Out-of-Time (`97` days, `11:15`, `5.7 bps` RT)
- **Data:** Deleted 2 stale duplicate files (`NSE_CNXFINANCE_30m.csv`, `NSE_CNXIT_30m.csv`). Re-fetched and MD5-verified all 5 unique `NSE_DLY_*_30m.csv` files (`NIFTY`, `BANKNIFTY`, `CNXFINANCE`, `CNXIT`, `NIFTY_MID_SELECT`), `0` NaNs, `0` bad OHLC. Fixed `tv_bridge.py` WebSocket stale-bar race condition (`_peek_last_bar` wait loop).
- **Raw Individual Models (`5.7 bps` RT):** `Ridge_v4` **`+9.13% / Sh +2.38 / VT12 +2.15`** (`IC +0.1023`); `LPatchTST` **`+8.57% / Sh +2.28 / VT12 +2.09`** (`IC +0.1104`); `TabM_v3` **`+8.24% / Sh +2.20 / VT12 +2.13`** (`IC +0.0696`); `TimeMixer_lite` `+4.88% / +1.40` (`VT12 +1.51`); `MomentumTCN` `+4.46% / +1.21` (`IC +0.1110`); `MASTER_lite` `+2.94% / +0.66` (dm: `+6.16% / +1.41 / VT12 +1.69`); `hgb_v3` `+1.65% / +0.52` (`MDD -3.6%`); `TabM_v4` `+0.51% / +0.13` (dm: `+7.03% / +1.80 / VT12 +2.03`); `catboost_v3` `-1.09% / -0.34`; `catboost_v4` `-6.55% / -1.92` (`IC +0.0113`). `Buy&Hold (EW 5)`: `+3.08% / Sh +0.65 / MDD -8.3%`.
- **Ensembles:**
  - **`WFV Winner EW (6, raw-z)`** (`Ridge_v4`, `TabM_v3`, `catboost_v3`, `MASTER_lite`, `MomentumTCN`, `TimeMixer_lite`): `IC +0.1140` | **`Cum=+9.13%`, `Sh=+2.29`, `MDD=-4.1%`, `VT12 Sh=+2.45`, `MDD=-4.3%`** *(consistent #1 on BOTH 8-yr WFV and 5-idx unseen!)*
  - **`Family-Slot Desk (7, raw-z)`**: **`IC +0.1144`** | `Cum=+7.37%`, `Sh=+1.87`, **`MDD=-3.8%`**, `VT12 Sh=+1.88` *(5/5 indices positive return/Sharpe/IC; beat BH 4/5 months; **`MIDCPNIFTY` `+22.05% / Sh +3.73 / IC +0.209` vs BH `-4.58%`**!)*
  - `Family-Slot Desk (7, dm)`: `Cum=+4.78%`, `Sh=+1.41`, `VT12 Sh=+1.49`.
- **Verdict:** **VALIDATED ACROSS 5 UNIQUE UNSEEN INDICES.** Switched `paper_trader` default `specialist_demean=False` (`raw-z` won on both 8-yr WFV and 5-index unseen). Long-run expectation remains 8-yr WFV **`VT12 Sh ~1.6–1.7`**. Keep `catboost_v4` cautiously blended (don't drop on 97d alone since it crushed 2022/2025/2026Q1, and `v3` dominates recent 5-sector generalization).
