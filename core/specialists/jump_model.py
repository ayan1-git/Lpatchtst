"""Causal Statistical Jump Model (Shu, Yu & Mulvey, 2024-2025).

Identifies persistent market regimes (e.g. Bull-LowVol / Chop / Bear-HighVol)
using an explicit jump penalty `jump_penalty` that eliminates HMM chatter and
excessive switching turnover.

Strict zero-leakage protocol:
  - `fit(X_train)` learns state centroids via coordinate descent on TRAIN ONLY.
  - `decode_causal(X_stream)` runs strictly forward filtered DP (never peeks
    at future rows `t+1, ...`)!
"""
from __future__ import annotations

import numpy as np


class StatisticalJumpModel:
    def __init__(self, n_states: int = 3, jump_penalty: float = 15.0, n_init: int = 8, max_iter: int = 25, seed: int = 42) -> None:
        self.n_states = int(n_states)
        self.jump_penalty = float(jump_penalty)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.centers_: np.ndarray | None = None

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.mean_) / self.std_, -5.0, 5.0)

    def _viterbi(self, Z: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, float]:
        T = Z.shape[0]
        K = centers.shape[0]
        lam = self.jump_penalty
        # Squared Euclidean loss matrix (T, K)
        loss = ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        dp = np.zeros((T, K), dtype=np.float64)
        bp = np.zeros((T, K), dtype=np.int64)
        dp[0] = loss[0]
        for t in range(1, T):
            prev = dp[t - 1]
            # Transition cost matrix: prev_state i -> cur_state j
            for j in range(K):
                costs = prev + lam
                costs[j] = prev[j]
                best_i = int(np.argmin(costs))
                dp[t, j] = loss[t, j] + costs[best_i]
                bp[t, j] = best_i
        states = np.zeros(T, dtype=np.int64)
        states[-1] = int(np.argmin(dp[-1]))
        total_obj = float(dp[-1, states[-1]])
        for t in range(T - 2, -1, -1):
            states[t] = bp[t + 1, states[t + 1]]
        return states, total_obj

    def fit(self, X_train: np.ndarray, ret_col_idx: int = 0) -> "StatisticalJumpModel":
        """Fit centroids on TRAIN only; order states from Bear(0) -> Chop -> Bull(K-1)."""
        X = np.asarray(X_train, dtype=np.float64)
        self.mean_ = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        Z = self._standardize(np.nan_to_num(X, nan=0.0))

        rng = np.random.default_rng(self.seed)
        best_obj = np.inf
        best_centers = None
        for _ in range(self.n_init):
            init_idx = rng.choice(len(Z), size=self.n_states, replace=False)
            centers = Z[init_idx].copy()
            prev_states = None
            obj = np.inf
            for _it in range(self.max_iter):
                states, obj = self._viterbi(Z, centers)
                if prev_states is not None and np.array_equal(states, prev_states):
                    break
                prev_states = states
                for k in range(self.n_states):
                    m = states == k
                    if m.sum() >= 3:
                        centers[k] = Z[m].mean(axis=0)
            if obj < best_obj:
                best_obj = obj
                best_centers = centers.copy()

        # Sort states consistently by mean return coordinate (0 = most bearish)
        order = np.argsort(best_centers[:, ret_col_idx])
        self.centers_ = best_centers[order]
        return self

    def decode_causal(self, X_stream: np.ndarray, prev_dp: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Strictly forward causal decoding: state[t] depends ONLY on X_stream[:t+1]."""
        Z = self._standardize(np.nan_to_num(np.asarray(X_stream, dtype=np.float64), nan=0.0))
        T, K = Z.shape[0], self.n_states
        lam = self.jump_penalty
        loss = ((Z[:, None, :] - self.centers_[None, :, :]) ** 2).sum(axis=2)
        dp = np.zeros(K, dtype=np.float64) if prev_dp is None else prev_dp.copy()
        states = np.zeros(T, dtype=np.int64)
        for t in range(T):
            if prev_dp is None and t == 0:
                dp = loss[0].copy()
            else:
                nxt = np.zeros(K, dtype=np.float64)
                for j in range(K):
                    costs = dp + lam
                    costs[j] = dp[j]
                    nxt[j] = loss[t, j] + np.min(costs)
                dp = nxt
            states[t] = int(np.argmin(dp))
        return states, dp
