from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)
from scipy.stats import spearmanr, pointbiserialr, ks_2samp
import numpy as np
from typing import List, Dict



def compute_classification_metrics(y_true: List[int], y_pred: List[int]) -> dict:
    """
    Compute classification metrics for binary classification.

    Args:
        y_true (List[int]): List of true labels (0 or 1).
        y_pred (List[int]): List of predicted labels (0 or 1).

    Returns:
        dict: A dictionary containing accuracy, precision, recall, and F1 score.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0)
    }
    return metrics


def compute_continuous_metrics(y_true: List[int], y_scores: List[float]) -> Dict:
    """
    Compute evaluation metrics for continuous scores against binary labels,
    including p-values for statistical significance.

    Args:
        y_true (List[int]): Ground truth binary labels (0 or 1).
        y_scores (List[float]): Continuous scores (0 to 1).

    Returns:
        Dict: Dictionary with all evaluation metrics.
    """

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)

    metrics = {}

    # =========================
    # 1. Core metrics
    # =========================

    # ROC-AUC
    metrics["roc_auc"] = roc_auc_score(y_true, y_scores)

    # PR-AUC
    metrics["pr_auc"] = average_precision_score(y_true, y_scores)

    # Spearman correlation + p-value
    spearman_corr, spearman_p = spearmanr(y_true, y_scores)
    metrics["spearman"] = spearman_corr
    metrics["spearman_p"] = spearman_p

    # Point-biserial correlation + p-value
    pb_corr, pb_p = pointbiserialr(y_true, y_scores)
    metrics["point_biserial"] = pb_corr
    metrics["point_biserial_p"] = pb_p

    # =========================
    # 2. Separation analysis
    # =========================

    scores_pos = y_scores[y_true == 1]
    scores_neg = y_scores[y_true == 0]

    # Mean and std per class
    metrics["mean_pos"] = float(np.mean(scores_pos)) if len(scores_pos) > 0 else 0.0
    metrics["std_pos"] = float(np.std(scores_pos)) if len(scores_pos) > 0 else 0.0

    metrics["mean_neg"] = float(np.mean(scores_neg)) if len(scores_neg) > 0 else 0.0
    metrics["std_neg"] = float(np.std(scores_neg)) if len(scores_neg) > 0 else 0.0

    # =========================
    # 3. Cohen's d (effect size)
    # =========================

    def cohens_d(x, y):
        nx = len(x)
        ny = len(y)
        if nx < 2 or ny < 2:
            return 0.0

        mean_x, mean_y = np.mean(x), np.mean(y)
        var_x, var_y = np.var(x, ddof=1), np.var(y, ddof=1)

        pooled_std = np.sqrt(((nx - 1) * var_x + (ny - 1) * var_y) / (nx + ny - 2))

        if pooled_std == 0:
            return 0.0

        return (mean_x - mean_y) / pooled_std

    metrics["cohens_d"] = cohens_d(scores_pos, scores_neg)

    # =========================
    # 4. KS test (stat + p-value)
    # =========================

    if len(scores_pos) > 0 and len(scores_neg) > 0:
        ks_stat, ks_p = ks_2samp(scores_pos, scores_neg)
        metrics["ks_stat"] = ks_stat
        metrics["ks_p"] = ks_p
    else:
        metrics["ks_stat"] = 0.0
        metrics["ks_p"] = 1.0

    return metrics


