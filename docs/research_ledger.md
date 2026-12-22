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
