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
- **Verdict:** KEEP & FREEZE hyperparameters pending multi-slot, beta/2025-vs-2026, and 8-year `LPatchTST` walk-forward stress tests.
