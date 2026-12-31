"""Drift monitoring, statistical tests, delayed-label join, and hysteresis alerts."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from modelserve.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bin_edges: np.ndarray | list[float] | None = None,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) with quantile bins and empty-bin smoothing.

    Formula: PSI = sum_i (a_i - e_i) * ln(a_i / e_i).
    """
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_arr = exp_arr[~np.isnan(exp_arr)]
    act_arr = act_arr[~np.isnan(act_arr)]

    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    if bin_edges is None:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(exp_arr, quantiles))
    else:
        edges = np.unique(np.asarray(bin_edges, dtype=float))

    if len(edges) < 2:
        return 0.0

    # Extend outer edges to -inf / +inf so out-of-range actual values are captured
    edges_ext = edges.copy()
    edges_ext[0] = -np.inf
    edges_ext[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges_ext)
    act_counts, _ = np.histogram(act_arr, bins=edges_ext)

    exp_props = exp_counts / max(int(exp_counts.sum()), 1)
    act_props = act_counts / max(int(act_counts.sum()), 1)

    # Smooth zero bins and renormalize so proportions sum to 1.0
    exp_smooth = np.where(exp_props == 0.0, eps, exp_props)
    act_smooth = np.where(act_props == 0.0, eps, act_props)
    exp_smooth = exp_smooth / exp_smooth.sum()
    act_smooth = act_smooth / act_smooth.sum()

    psi = float(np.sum((act_smooth - exp_smooth) * np.log(act_smooth / exp_smooth)))
    return max(0.0, psi)


def compute_ks_2samp(expected: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_arr = exp_arr[~np.isnan(exp_arr)]
    act_arr = act_arr[~np.isnan(act_arr)]
    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0, 1.0
    res = stats.ks_2samp(exp_arr, act_arr)
    return float(res.statistic), float(res.pvalue)


def compute_chi_square_categorical(
    expected_counts: dict[str, int], actual_values: list[str]
) -> tuple[float, float]:
    """Compute Pearson chi-square test for categorical frequency shift."""
    if not actual_values or not expected_counts:
        return 0.0, 1.0

    categories = sorted(set(expected_counts.keys()) | set(actual_values))
    exp_vec = np.array([expected_counts.get(c, 0) for c in categories], dtype=float)
    total_exp = exp_vec.sum()
    if total_exp <= 0:
        return 0.0, 1.0

    act_counts_map: dict[str, int] = {}
    for v in actual_values:
        act_counts_map[v] = act_counts_map.get(v, 0) + 1
    act_vec = np.array([act_counts_map.get(c, 0) for c in categories], dtype=float)
    total_act = act_vec.sum()
    if total_act <= 0:
        return 0.0, 1.0

    # Expected frequencies scaled to actual sample size; smooth tiny zeros
    exp_scaled = (exp_vec / total_exp) * total_act
    exp_scaled = np.where(exp_scaled <= 0.0, 1e-6, exp_scaled)
    exp_scaled = exp_scaled * (total_act / exp_scaled.sum())

    stat, pval = stats.chisquare(f_obs=act_vec, f_exp=exp_scaled)
    return float(stat), float(pval)


def benjamini_hochberg(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg FDR control across m hypotheses."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    rejected = [False] * m
    max_k = -1
    for rank, (_, p) in enumerate(indexed, start=1):
        if p <= (rank / m) * alpha:
            max_k = rank
    if max_k > 0:
        for rank, (orig_idx, _) in enumerate(indexed, start=1):
            if rank <= max_k:
                rejected[orig_idx] = True
    return rejected


def bonferroni(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Bonferroni FWER control across m hypotheses."""
    m = len(p_values)
    if m == 0:
        return []
    threshold = alpha / m
    return [p <= threshold for p in p_values]


@dataclass
class AlertState:
    """Alert state machine with hysteresis and cooldown."""

    active: bool = False
    consecutive_breaches: int = 0
    consecutive_clears: int = 0
    last_fired_ts: float = -math.inf
    last_reason: str = ""


class DriftAndPerformanceMonitor:
    """Monitors feature drift, prediction drift, and delayed-label performance."""

    def __init__(
        self,
        reference_stats: dict[str, Any] | None = None,
        window_size: int = 100,
        psi_threshold: float = 0.2,
        alpha: float = 0.05,
        hysteresis_trigger: int = 2,
        hysteresis_clear: int = 2,
        cooldown_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.window_size = window_size
        self.psi_threshold = psi_threshold
        self.alpha = alpha
        self.hysteresis_trigger = hysteresis_trigger
        self.hysteresis_clear = hysteresis_clear
        self.cooldown_seconds = cooldown_seconds
        self.clock = clock or time.monotonic

        self.reference_stats: dict[str, Any] = reference_stats or {}
        self.feature_window: deque[dict[str, Any]] = deque(maxlen=window_size)
        self.prob_window: deque[float] = deque(maxlen=window_size)

        # Delayed-label store: prediction_id -> {pred, prob, timestamp, label}
        self._predictions: dict[str, dict[str, Any]] = {}
        self._prediction_order: deque[str] = deque(maxlen=10000)

        self.alert_state = AlertState()

    def set_reference_stats(self, reference_stats: dict[str, Any]) -> None:
        """Update reference statistics when a new model is loaded."""
        self.reference_stats = reference_stats

    def record_prediction(
        self,
        prediction_id: str,
        features: dict[str, Any],
        pred_label: int,
        pred_prob: float,
    ) -> None:
        """Record a served prediction into the ring buffer and label-join table."""
        self.feature_window.append(features)
        self.prob_window.append(float(pred_prob))

        if len(self._prediction_order) == self._prediction_order.maxlen:
            oldest = self._prediction_order.popleft()
            self._predictions.pop(oldest, None)
        self._prediction_order.append(prediction_id)
        self._predictions[prediction_id] = {
            "pred": int(pred_label),
            "prob": float(pred_prob),
            "timestamp": self.clock(),
            "label": None,
        }

    def record_feedback(self, prediction_id: str, ground_truth: int) -> bool:
        """Join delayed ground-truth label to a prior prediction."""
        if prediction_id not in self._predictions:
            return False
        self._predictions[prediction_id]["label"] = int(ground_truth)
        return True

    def compute_drift_report(self) -> dict[str, Any]:
        """Compute per-feature PSI, KS/chi-square, BH-adjusted alerts, and prediction drift."""
        n = len(self.feature_window)
        if n == 0 or not self.reference_stats:
            return {
                "window_count": n,
                "drift_detected": False,
                "alert_active": self.alert_state.active,
                "features": {},
                "prediction_drift": {"psi": 0.0, "ks_stat": 0.0, "ks_pvalue": 1.0},
            }

        num_refs = self.reference_stats.get("numeric", {})
        cat_refs = self.reference_stats.get("categorical", {})
        prob_ref = self.reference_stats.get("prediction_probs", {})

        feature_names: list[str] = []
        p_values: list[float] = []
        per_feature: dict[str, dict[str, Any]] = {}

        for feat in NUMERIC_FEATURES:
            ref = num_refs.get(feat)
            if not ref:
                continue
            raw_vals = [row.get(feat) for row in self.feature_window]
            missing_count = sum(
                1 for v in raw_vals if v is None or (isinstance(v, float) and math.isnan(v))
            )
            missing_rate = missing_count / n
            vals = np.array(
                [
                    float(v)
                    for v in raw_vals
                    if v is not None and not (isinstance(v, float) and math.isnan(v))
                ],
                dtype=float,
            )
            ref_arr = np.asarray(ref["sample"], dtype=float)
            psi = compute_psi(ref_arr, vals, bin_edges=ref.get("bin_edges"))
            ks_stat, ks_p = compute_ks_2samp(ref_arr, vals)

            feature_names.append(feat)
            p_values.append(ks_p)
            per_feature[feat] = {
                "type": "numeric",
                "psi": psi,
                "test": "ks_2samp",
                "stat": ks_stat,
                "p_value": ks_p,
                "missing_rate": missing_rate,
            }

        for feat in CATEGORICAL_FEATURES:
            ref_counts = cat_refs.get(feat)
            if not ref_counts:
                continue
            vals_cat = [
                str(row.get(feat)) for row in self.feature_window if row.get(feat) is not None
            ]
            chi_stat, chi_p = compute_chi_square_categorical(ref_counts, vals_cat)
            feature_names.append(feat)
            p_values.append(chi_p)
            per_feature[feat] = {
                "type": "categorical",
                "psi": None,
                "test": "chi_square",
                "stat": chi_stat,
                "p_value": chi_p,
            }

        bh_rejected = benjamini_hochberg(p_values, alpha=self.alpha)
        bonf_rejected = bonferroni(p_values, alpha=self.alpha)

        any_psi_breach = False
        any_bh_breach = False
        any_missing_breach = False
        for idx, feat in enumerate(feature_names):
            info = per_feature[feat]
            info["bh_rejected"] = bh_rejected[idx]
            info["bonferroni_rejected"] = bonf_rejected[idx]
            if info.get("psi") is not None and info["psi"] >= self.psi_threshold:
                any_psi_breach = True
            if bh_rejected[idx]:
                any_bh_breach = True
            if info.get("missing_rate", 0.0) >= 0.15:
                any_missing_breach = True

        # Prediction probability drift
        pred_psi = 0.0
        pred_ks_stat = 0.0
        pred_ks_p = 1.0
        if prob_ref and len(self.prob_window) > 0:
            ref_probs = np.asarray(prob_ref["sample"], dtype=float)
            act_probs = np.asarray(list(self.prob_window), dtype=float)
            pred_psi = compute_psi(ref_probs, act_probs, bin_edges=prob_ref.get("bin_edges"))
            pred_ks_stat, pred_ks_p = compute_ks_2samp(ref_probs, act_probs)

        raw_breach = any_psi_breach or any_bh_breach or any_missing_breach
        self._update_alert_state(raw_breach, reason="drift_threshold_breached")

        return {
            "window_count": n,
            "drift_detected": raw_breach,
            "alert_active": self.alert_state.active,
            "consecutive_breaches": self.alert_state.consecutive_breaches,
            "features": per_feature,
            "prediction_drift": {
                "psi": pred_psi,
                "ks_stat": pred_ks_stat,
                "ks_pvalue": pred_ks_p,
            },
        }

    def _update_alert_state(self, breached: bool, reason: str) -> None:
        now = self.clock()
        if breached:
            self.alert_state.consecutive_breaches += 1
            self.alert_state.consecutive_clears = 0
            if (
                not self.alert_state.active
                and self.alert_state.consecutive_breaches >= self.hysteresis_trigger
                and (now - self.alert_state.last_fired_ts) >= self.cooldown_seconds
            ):
                self.alert_state.active = True
                self.alert_state.last_fired_ts = now
                self.alert_state.last_reason = reason
        else:
            self.alert_state.consecutive_breaches = 0
            self.alert_state.consecutive_clears += 1
            if (
                self.alert_state.active
                and self.alert_state.consecutive_clears >= self.hysteresis_clear
            ):
                self.alert_state.active = False

    def compute_performance_report(self) -> dict[str, Any]:
        """Compute accuracy, precision, recall, F1 over predictions with joined labels."""
        labeled = [v for v in self._predictions.values() if v["label"] is not None]
        total_preds = len(self._predictions)
        if not labeled:
            return {
                "total_predictions": total_preds,
                "labeled_count": 0,
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
            }

        tp = sum(1 for r in labeled if r["pred"] == 1 and r["label"] == 1)
        tn = sum(1 for r in labeled if r["pred"] == 0 and r["label"] == 0)
        fp = sum(1 for r in labeled if r["pred"] == 1 and r["label"] == 0)
        fn = sum(1 for r in labeled if r["pred"] == 0 and r["label"] == 1)

        n = len(labeled)
        acc = (tp + tn) / n
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        return {
            "total_predictions": total_preds,
            "labeled_count": n,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
