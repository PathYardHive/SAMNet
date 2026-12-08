import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

# This module lives in samnet/statistic/, so samnet/ must be added to sys.path to import config
SAMNET_ROOT = Path(__file__).resolve().parent.parent
if str(SAMNET_ROOT) not in sys.path:
    sys.path.insert(0, str(SAMNET_ROOT))

from config import *

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute the core classification metrics: ACC, macro F1 and weighted F1."""
    return {
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted")
    }

def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = BOOTSTRAP_N,
    random_state: int = RANDOM_STATE_STAT
) -> dict:
    """
    Bootstrap resampling to estimate the 95% confidence interval
    Returns: point estimate, CI lower bound and upper bound for each metric
    """
    rng = np.random.default_rng(random_state)
    n_samples = len(y_true)
    metric_names = ["acc", "macro_f1", "weighted_f1"]
    bootstrap_results = {k: [] for k in metric_names}

    # resample with replacement
    for _ in range(n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        metrics = calculate_metrics(y_true[idx], y_pred[idx])
        for k in metric_names:
            bootstrap_results[k].append(metrics[k])

    # point estimate and 95% CI (2.5% / 97.5% percentiles)
    point_estimates = calculate_metrics(y_true, y_pred)
    ci_result = {}
    for k in metric_names:
        values = np.array(bootstrap_results[k])
        ci_low = np.percentile(values, 2.5)
        ci_high = np.percentile(values, 97.5)
        ci_result[k] = {
            "point": point_estimates[k],
            "ci_low": ci_low,
            "ci_high": ci_high
        }
    return ci_result

def mcnemar_pairwise_test(
    y_true: np.ndarray,
    y_pred_modelA: np.ndarray,
    y_pred_modelB: np.ndarray
) -> float:
    """
    Paired McNemar test: compares the error rates of two models on the same test set
    Inputs: ground truth, model A predictions, model B predictions
    Output: p-value
    """
    # binarise: correct=1, wrong=0
    correct_A = (y_pred_modelA == y_true).astype(int)
    correct_B = (y_pred_modelB == y_true).astype(int)

    # count the discordant samples: A right / B wrong and A wrong / B right
    b = np.sum((correct_A == 1) & (correct_B == 0))  # A right, B wrong
    c = np.sum((correct_A == 0) & (correct_B == 1))  # A wrong, B right

    n_discordant = b + c
    if n_discordant == 0:
        return 1.0  # no discordant samples, no significant difference

    # two-sided exact binomial test, H0: b/(b+c) = 0.5
    k = min(b, c)
    result = binomtest(k, n=n_discordant, p=0.5, alternative='two-sided')
    return result.pvalue

def multiple_comparison_correction(p_values: list, method: str = CORRECTION_METHOD) -> np.ndarray:
    """Multiple-comparison correction: bonferroni or fdr (Benjamini-Hochberg)."""
    p_array = np.array(p_values, dtype=float)
    n = len(p_array)

    if n == 0:
        return p_array
    if method == "bonferroni":
        corrected = np.clip(p_array * len(p_array), 0.0, 1.0)
    elif method == "fdr":
        # Benjamini-Hochberg FDR correction
        sorted_idx = np.argsort(p_array)
        sorted_p = p_array[sorted_idx]
        # corrected p-values
        corrected_sorted = sorted_p * n / (np.arange(n) + 1)
        # enforce monotonicity (running minimum from the largest p-value)
        corrected_sorted = np.minimum.accumulate(corrected_sorted[::-1])[::-1]
        # map back to the original order
        corrected = np.zeros_like(p_array)
        corrected[sorted_idx] = corrected_sorted
        # clip to [0, 1]
        corrected = np.clip(corrected, 0.0, 1.0)
    else:  # fdr
        corrected = p_array

    return corrected

def get_significance_mark(p_value: float) -> str:
    """Return the significance marker for a p-value."""
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    else:
        return ""

def format_ci_result(ci_dict: dict, metric_name: str, percent: bool = True) -> str:
    """point estimate [CI low, CI high]"""
    item = ci_dict[metric_name]
    if percent:
        return f"{item['point']*100:.2f}% [{item['ci_low']*100:.2f}%, {item['ci_high']*100:.2f}%]"
    else:
        return f"{item['point']:.4f} [{item['ci_low']:.4f}, {item['ci_high']:.4f}]"
