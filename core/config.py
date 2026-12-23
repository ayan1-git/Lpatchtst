"""Central configuration for the LPatchTST multi-asset forecasting pipeline.

Single source of truth imported by features.py, data_loader.py, model.py,
loss.py, backtest_engine.py, train.py, evaluate.py, and inference.py.
"""
from __future__ import annotations

import glob
import os

# ─────────────────────────────────────────────────────────────────────────────
# Paths & Data
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR = "data"
DATA_FILES = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))

MODELS_DIR = "models"
RESULTS_DIR = "results"
MODEL_BUNDLE_PATH = os.path.join(MODELS_DIR, "lpatchtst_bundle.pt")
HGB_MODEL_PATH = os.path.join(MODELS_DIR, "hgb_baseline.pkl")
POLICY_PATH = os.path.join(MODELS_DIR, "best_policy.json")
TEST_METRICS_PATH = os.path.join(RESULTS_DIR, "test_metrics.json")
BACKTEST_CSV_PATH = os.path.join(RESULTS_DIR, "backtest_results.csv")

# Regular NSE intraday 30-min bar bounds (drops rare Muhurat evening sessions).
SESSION_START_HHMM = 915
SESSION_END_HHMM = 1515
BARS_PER_DAY = 13

# ─────────────────────────────────────────────────────────────────────────────
# Features (v3: 100% stationary, OHLC + calendar, no raw prices, no volume)
# ─────────────────────────────────────────────────────────────────────────────
RET_NORM_HORIZONS = [1, 2, 4, 6, 13, 26, 52, 96, 130]
VOL_FAST_SPAN = 13
VOL_NORM_SPAN = 60
VOL_SLOW_SPAN = 260
VOL_Z_WINDOW = 520
VOL_Z_MIN_PERIODS = 130
RANGE_MA_FAST = 13
RANGE_MA_SLOW = 65
MOM_STAT_WINDOW = 26
PRICE_POS_WINDOWS = [13, 26, 65, 130]
EFFICIENCY_WINDOWS = [13, 39, 130]
RSI_PERIOD = 14
FE_WARMUP_BARS = 300  # Extra bars fetched at live inference for feature warmup

# Scaler
SCALER_CLIP = 6.0

# ─────────────────────────────────────────────────────────────────────────────
# Targets (dense vol-normalized forward returns, realistic open[t+1] fill)
# ─────────────────────────────────────────────────────────────────────────────
# Distinct multi-task prediction heads (NEVER mixed into a single target).
HORIZONS = [4, 13, 26, 52]
PRIMARY_HORIZON = 13  # 1 trading day (13 x 30-min bars)
TARGET_CLIP = 5.0
PRIMARY_HORIZON_LOSS_WEIGHT = 2.0
AUX_HORIZON_LOSS_WEIGHT = 0.5

# Legacy bracket/ATR overlay (used only for optional risk-overlay backtests).
ATR_PERIOD = 14
ORACLE_MAX_HOLD = 13
ORACLE_SL_ATR_MULT = 2.0
ORACLE_TP_ATR_MULT = 3.5
ORACLE_ENABLE_TRAILING = False
ORACLE_TRAIL_ATR_MULT = 2.5

# ─────────────────────────────────────────────────────────────────────────────
# Splits (calendar-aligned, strictly purged between splits)
# ─────────────────────────────────────────────────────────────────────────────
# Purge gap >= max(HORIZONS) + 13 bars (~5 trading days -> 16 calendar days).
TRAIN_END_DATE = "2025-03-30"
VAL_START_DATE = "2025-04-08"
VAL_END_DATE = "2026-04-08"
#TEST_START_DATE = "2025-01-01"

# Rolling expanding walk-forward years (for --wfv mode)
WFV_TEST_YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]

# ─────────────────────────────────────────────────────────────────────────────
# Execution, Policy & Costs
# ─────────────────────────────────────────────────────────────────────────────
# Default realistic NIFTY index futures round-trip cost = 4 bps (0.04%).
# evaluate.py ALWAYS reports sensitivity across COST_GRID_RT as well.
FEE_PER_SIDE = 0.00015
SLIPPAGE = 0.00005
ROUND_TRIP_COST = (FEE_PER_SIDE + SLIPPAGE) * 2.0
COST_GRID_RT = [0.0, 0.0004, 0.0008, 0.0015, 0.0030]

# Default daily rebalance bar (11:15 decision -> 11:45 open fill, continuous
# live market hours avoiding 09:15 auction & 15:15 15-min close bar).
REBALANCE_TOD = "11:15"

# Symmetric L/S modes avoid overfitting `long_flat` to bull validation eras.
POLICY_MODES = ["sign", "continuous"]
POLICY_DEADBANDS = [0.0, 0.25, 0.50]
POLICY_DEMEAN_OPTIONS = [False, True]
POLICY_MIN_TRADES_VAL = 50

# ─────────────────────────────────────────────────────────────────────────────
# Architecture (Compact LPatchTST: gated current-bar MLP + patch Transformer)
# ─────────────────────────────────────────────────────────────────────────────
# Sized specifically for low-SNR financial returns to avoid memorizing
# correlated historical macro regimes, while letting nonlinear current-bar
# interactions coexist cleanly with multi-day patch sequence context.
LOOKBACK_WINDOW = 260     # 20 trading days of 30-min bars
PATCH_LEN = 13            # 1 trading day per patch
STRIDE = 6                # half-day stride (~43 right-aligned patches)
STEM_DIM = 16             # shared per-bar bottleneck before temporal patching
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
FFN_MULT = 2.0
DROPOUT = 0.45
DROP_PATH = 0.20
FEAT_DROP = 0.10          # feature-channel dropout during training
PATCH_DROP = 0.10         # random historical-patch dropout (never drops last patch)
USE_LAST_BAR_SKIP = True
USE_LINEAR_SKIP = True

# ─────────────────────────────────────────────────────────────────────────────
# Training (Kaggle T4/P100 GPU & local CPU friendly)
# ─────────────────────────────────────────────────────────────────────────────
SEED = 42
N_SEEDS = 3
EPOCHS = 12
BATCH_SIZE = 512
EVAL_BATCH_SIZE = 1024
LEARNING_RATE = 4e-5
MIN_LR_RATIO = 0.05
WEIGHT_DECAY = 3e-1
WARMUP_FRAC = 0.15
GRAD_CLIP = 1.0
PATIENCE = 5              # in evals (2 evals/epoch -> 2.5 epochs patience)
EVALS_PER_EPOCH = 2       # evaluate twice/epoch to catch exact IC peak
EMA_DECAY = 0.997
FEATURE_NOISE_STD = 0.15
TRAIN_STRIDE = 1          # Subsample bar step inside training split (1 = all bars)
NUM_WORKERS = 0           # GPU-resident gather needs no worker processes
USE_AMP = True

# Multi-task loss weights (SmoothL1-led so predictions stay well-calibrated)
LOSS_HUBER_BETA = 1.0
LOSS_HUBER_WEIGHT = 1.0
LOSS_IC_WEIGHT = 0.05
LOSS_DIR_WEIGHT = 0.20
LOSS_NLL_WEIGHT = 0.05

# Baselines
RIDGE_ALPHAS = [1e3, 1e4, 1e5, 5e5, 2e6]
HGB_TRAIN_STRIDE = 2
HGB_PARAMS = {
    "max_depth": 3,
    "max_iter": 150,
    "learning_rate": 0.03,
    "min_samples_leaf": 500,
    "l2_regularization": 50.0,
}

# ─────────────────────────────────────────────────────────────────────────────
# Validation Guardrails
# ─────────────────────────────────────────────────────────────────────────────
if PRIMARY_HORIZON not in HORIZONS:
    raise ValueError(
        f"PRIMARY_HORIZON={PRIMARY_HORIZON} must be in HORIZONS={HORIZONS}"
    )
