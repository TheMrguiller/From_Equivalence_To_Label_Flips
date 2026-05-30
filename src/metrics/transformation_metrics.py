"""Evaluation utilities for semantic transformation metrics.

This module implements the metrics described in the manuscript: baseline
predictive performance (classification + score-based discrimination /
correlation / distributional separation), transformation-aware consistency
for discrete and continuous outputs, and semantic boundary sensitivity (separation
between preservation and flipping transformations).
"""

from typing import List, Dict, Literal, Optional

import numpy as np
from scipy.stats import spearmanr, ks_2samp, pointbiserialr
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x)
    y = np.asarray(y)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return float(0.0)
    var_x = np.var(x, ddof=1)
    var_y = np.var(y, ddof=1)
    pooled_std = np.sqrt(((nx - 1) * var_x + (ny - 1) * var_y) / (nx + ny - 2))
    return float((np.mean(x) - np.mean(y)) / pooled_std) if pooled_std > 0 else 0.0


def compute_baseline_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_scores: Optional[List[float]] = None,
    pos_label: int = 1,
) -> Dict[str, float]:
    """Compute baseline predictive performance and score-based diagnostics.

    Returns standard classification metrics and, when `y_scores` are provided,
    discrimination (ROC-AUC, PR-AUC), correlation (Spearman, point-biserial)
    and distributional separation (Cohen's d, KS).
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    metrics: Dict[str, float] = {}

    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

    if y_scores is None:
        metrics.update(
            {
                "roc_auc": float("nan"),
                "pr_auc": float("nan"),
                "spearman_r": float("nan"),
                "spearman_p": float("nan"),
                "pointbiserial_r": float("nan"),
                "pointbiserial_p": float("nan"),
                "cohens_d_scores": float("nan"),
                "ks_stat_scores": float("nan"),
                "ks_p_scores": float("nan"),
            }
        )
        return metrics

    scores = np.asarray(y_scores)

    # ROC-AUC and PR-AUC require both classes to be present
    if len(np.unique(y_true)) > 1:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        except Exception:
            metrics["roc_auc"] = float("nan")
        try:
            metrics["pr_auc"] = float(average_precision_score(y_true, scores))
        except Exception:
            metrics["pr_auc"] = float("nan")
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    # Correlation metrics between continuous score and label
    try:
        spearman_r, spearman_p = spearmanr(scores, y_true)
        metrics["spearman_r"] = float(spearman_r)
        metrics["spearman_p"] = float(spearman_p)
    except Exception:
        metrics["spearman_r"] = float("nan")
        metrics["spearman_p"] = float("nan")

    try:
        pb_r, pb_p = pointbiserialr(y_true, scores)
        metrics["pointbiserial_r"] = float(pb_r)
        metrics["pointbiserial_p"] = float(pb_p)
    except Exception:
        metrics["pointbiserial_r"] = float("nan")
        metrics["pointbiserial_p"] = float("nan")

    # Distributional separation between positive/negative score distributions
    pos_scores = scores[y_true == pos_label]
    neg_scores = scores[y_true != pos_label]
    if len(pos_scores) > 0 and len(neg_scores) > 0:
        metrics["cohens_d_scores"] = float(cohens_d(pos_scores, neg_scores))
        ks_stat, ks_p = ks_2samp(pos_scores, neg_scores)
        metrics["ks_stat_scores"] = float(ks_stat)
        metrics["ks_p_scores"] = float(ks_p)
    else:
        metrics["cohens_d_scores"] = float("nan")
        metrics["ks_stat_scores"] = float("nan")
        metrics["ks_p_scores"] = float("nan")

    return metrics


def compute_discrete_consistency(
    y_pred_original: List[int],
    y_pred_transformed: List[int],
    transformation_type: Literal["invariance", "directional"],
) -> Dict[str, float]:
    """Compute transformation-aware consistency for discrete predictions.

    For `invariance`, returns P(M(x)=M(tau(x))). For `directional` (flip),
    returns P(M(x)!=M(tau(x))). Also returns flip/instability rates.
    """

    y_o = np.asarray(y_pred_original)
    y_t = np.asarray(y_pred_transformed)
    if len(y_o) != len(y_t):
        raise ValueError("Input lists must have the same length.")

    metrics: Dict[str, float] = {}

    equality = y_o == y_t
    inequality = y_o != y_t

    if transformation_type == "invariance":
        metrics["consistency"] = float(np.mean(equality))
        metrics["instability_rate"] = float(np.mean(inequality))
    elif transformation_type == "directional":
        metrics["directional_consistency"] = float(np.mean(inequality))
        metrics["directional_error_rate"] = float(np.mean(equality))
        metrics["flip_rate"] = float(np.mean(inequality))
    else:
        raise ValueError("transformation_type must be 'invariance' or 'directional'")

    return metrics


def compute_continuous_semantic_metrics(
    scores_original: List[float],
    scores_transformed: List[float],
    transformation_type: Literal["invariance", "directional"],
) -> Dict[str, float]:
    """Compute continuous-score based semantic consistency metrics.

    Implements the preservation regime (label-preserving) and the transformation
    regime (label-flipping) described in the paper. For directional changes
    returns directional statistics P_+, P_-, mu_+, mu_- as requested.
    """

    s_o = np.asarray(scores_original)
    s_t = np.asarray(scores_transformed)
    if len(s_o) != len(s_t):
        raise ValueError("Input lists must have the same length.")

    delta = s_t - s_o
    abs_delta = np.abs(delta)

    metrics: Dict[str, float] = {}

    # Common statistics
    metrics["mean_abs_delta"] = float(np.mean(abs_delta))
    metrics["std_abs_delta"] = float(np.std(abs_delta, ddof=0))
    metrics["mean_delta"] = float(np.mean(delta))
    metrics["std_delta"] = float(np.std(delta, ddof=0))
    metrics["original_score_mean"] = float(np.mean(s_o))
    metrics["original_score_std"] = float(np.std(s_o, ddof=0))
    metrics["transformed_score_mean"] = float(np.mean(s_t))
    metrics["transformed_score_std"] = float(np.std(s_t, ddof=0))

    if transformation_type == "invariance":
        # Preservation regime: small |Delta|
        metrics["preservation_mean_abs_delta"] = metrics["mean_abs_delta"]
        metrics["preservation_std_abs_delta"] = metrics["std_abs_delta"]

        # Distributional comparison between original and transformed scores
        try:
            ks_stat, ks_p = ks_2samp(s_o, s_t)
            metrics["ks_stat"] = float(ks_stat)
            metrics["ks_p"] = float(ks_p)
        except Exception:
            metrics["ks_stat"] = float("nan")
            metrics["ks_p"] = float("nan")

        try:
            spearman_r, spearman_p = spearmanr(s_o, s_t)
            metrics["spearman_r"] = float(spearman_r)
            metrics["spearman_p"] = float(spearman_p)
        except Exception:
            metrics["spearman_r"] = float("nan")
            metrics["spearman_p"] = float("nan")

    elif transformation_type == "directional":
        # Transformation regime: expect larger and directionally coherent shifts
        metrics["transformation_mean_abs_delta"] = metrics["mean_abs_delta"]
        metrics["transformation_std_abs_delta"] = metrics["std_abs_delta"]

        # Directional statistics
        p_plus = float(np.mean(delta >= 0))
        p_minus = float(np.mean(delta < 0))
        mu_plus = float(np.mean(delta[delta >= 0])) if np.any(delta >= 0) else float("nan")
        mu_minus = float(np.mean(delta[delta < 0])) if np.any(delta < 0) else float("nan")

        metrics["P_plus"] = p_plus
        metrics["P_minus"] = p_minus
        metrics["mu_plus"] = mu_plus
        metrics["mu_minus"] = mu_minus

        # Separation tests
        try:
            ks_stat, ks_p = ks_2samp(s_o, s_t)
            metrics["ks_stat"] = float(ks_stat)
            metrics["ks_p"] = float(ks_p)
        except Exception:
            metrics["ks_stat"] = float("nan")
            metrics["ks_p"] = float("nan")

        metrics["cohens_d"] = float(cohens_d(s_t, s_o))

    else:
        raise ValueError("transformation_type must be 'invariance' or 'directional'")

    return metrics


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """
    Cohen's d effect size between two distributions.

    Positive values mean:
        mean(x) > mean(y)

    In this setup:
        x = invariance deltas
        y = directional/flipping deltas

    Therefore:
        large positive d = good separation
    """

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    nx, ny = len(x), len(y)

    if nx < 2 or ny < 2:
        return float("nan")

    var_x = np.var(x, ddof=1)
    var_y = np.var(y, ddof=1)

    pooled_std = np.sqrt(
        ((nx - 1) * var_x + (ny - 1) * var_y) / (nx + ny - 2)
    )

    if pooled_std == 0:
        return float("nan")

    return float((np.mean(x) - np.mean(y)) / pooled_std)


def semantic_boundary_sensitivity(
    delta_preservation: List[float],
    delta_directional: List[float],
) -> Dict[str, float]:
    """
    Quantify semantic boundary discrimination between:

    - Preservation / invariance transformations
    - Directional / flipping transformations

    Expected behavior:
    ------------------
    Preservation deltas:
        close to 0
        (semantic similarity preserved)

    Directional deltas:
        strongly negative
        (semantic similarity decreases)

    Delta definition:
    -----------------
    delta = transformed_prediction - original_prediction

    Metrics:
    --------
    - ROC-AUC:
        ability to separate preservation vs directional transformations

    - Cohen's d:
        standardized effect size between both distributions

    - KS statistic:
        distributional difference between both groups
    """

    pres = np.asarray(delta_preservation, dtype=np.float64)
    flip = np.asarray(delta_directional, dtype=np.float64)

    metrics: Dict[str, float] = {}

    if len(pres) == 0 or len(flip) == 0:
        return {
            "auc_separation": float("nan"),
            "cohens_d": float("nan"),
            "ks_stat": float("nan"),
            "ks_p": float("nan"),
            "mean_pres": float(np.mean(pres)) if len(pres) > 0 else float("nan"),
            "mean_flip": float(np.mean(flip)) if len(flip) > 0 else float("nan"),
            "median_pres": float(np.median(pres)) if len(pres) > 0 else float("nan"),
            "median_flip": float(np.median(flip)) if len(flip) > 0 else float("nan"),
            "std_pres": float(np.std(pres)) if len(pres) > 0 else float("nan"),
            "std_flip": float(np.std(flip)) if len(flip) > 0 else float("nan"),
        }

    # ---------------------------------------------------------
    # ROC-AUC
    #
    # Positive class = preservation/invariance
    #
    # Higher values should correspond to preservation
    # because:
    #   preservation ~ 0
    #   directional << 0
    # ---------------------------------------------------------

    X = np.concatenate([pres, flip])

    y = np.concatenate([
        np.ones(len(pres)),   # preservation/invariance
        np.zeros(len(flip)),  # directional/flipping
    ])

    try:
        auc = (
            float(roc_auc_score(y, X))
            if len(np.unique(y)) > 1
            else float("nan")
        )
    except Exception:
        auc = float("nan")

    # ---------------------------------------------------------
    # KS-test
    # ---------------------------------------------------------

    ks_stat, ks_p = ks_2samp(pres, flip)

    # ---------------------------------------------------------
    # Cohen's d
    #
    # Positive d means:
    # preservation > directional
    # ---------------------------------------------------------

    d = cohens_d(pres, flip)

    # ---------------------------------------------------------
    # Store metrics
    # ---------------------------------------------------------

    metrics["auc_separation"] = auc
    metrics["cohens_d"] = float(d)

    metrics["ks_stat"] = float(ks_stat)
    metrics["ks_p"] = float(ks_p)

    metrics["mean_pres"] = float(np.mean(pres))
    metrics["mean_flip"] = float(np.mean(flip))

    metrics["median_pres"] = float(np.median(pres))
    metrics["median_flip"] = float(np.median(flip))

    metrics["std_pres"] = float(np.std(pres))
    metrics["std_flip"] = float(np.std(flip))

    return metrics
