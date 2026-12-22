"""Evaluation: ranking metrics, calibration, cost-based thresholds, interpretation."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             log_loss, precision_recall_curve, roc_auc_score,
                             roc_curve)

THRESHOLD_GRID = np.round(np.arange(0.01, 0.991, 0.01), 2)


# ---------------------------------------------------------------- ranking / probability quality
def ranking_metrics(y_true, proba):
    """ROC-AUC, Gini, KS, PR-AUC, Brier score, log-loss and calibration error."""
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    return {"roc_auc": auc, "gini": 2 * auc - 1, "ks": float(np.max(tpr - fpr)),
            "pr_auc": average_precision_score(y_true, proba),
            "brier": brier_score_loss(y_true, proba), "log_loss": log_loss(y_true, proba),
            "ece": expected_calibration_error(y_true, proba)}


def expected_calibration_error(y_true, proba, bins=10):
    """Average gap between predicted and observed default rate (equal-count bins)."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": proba})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False)
    grouped = frame.groupby("bin").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((grouped["n"] * (grouped["y"] - grouped["p"]).abs()).sum() / len(frame))


def reliability_table(y_true, proba, bins=10):
    """Mean predicted vs observed default rate per equal-count bin."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": proba})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False)
    return frame.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"))


def bootstrap_auc_interval(y_true, proba, resamples, seed, level=0.95):
    """Percentile bootstrap confidence interval of the ROC-AUC."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = []
    for _ in range(resamples):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(roc_auc_score(y_true[idx], proba[idx]))
    tail = (1 - level) / 2
    return float(np.quantile(scores, tail)), float(np.quantile(scores, 1 - tail))


# ---------------------------------------------------------------- decisions and costs
def confusion_counts(y_true, proba, threshold):
    """Counts (tn, fp, fn, tp) when applicants with proba >= threshold are rejected."""
    y_true = np.asarray(y_true)
    rejected = proba >= threshold
    tp = int(np.sum(rejected & (y_true == 1)))
    fp = int(np.sum(rejected & (y_true == 0)))
    fn = int(np.sum(~rejected & (y_true == 1)))
    tn = int(np.sum(~rejected & (y_true == 0)))
    return tn, fp, fn, tp


def cost_per_applicant(y_true, proba, threshold, fn_to_fp_ratio):
    """Average cost, in units of one wrongly rejected good borrower (FP = 1, FN = ratio)."""
    _, fp, fn, _ = confusion_counts(y_true, proba, threshold)
    return (fn_to_fp_ratio * fn + fp) / len(y_true)


def cost_curve(y_true, proba, fn_to_fp_ratio, grid=THRESHOLD_GRID):
    """Cost per applicant for each candidate threshold."""
    return pd.Series([cost_per_applicant(y_true, proba, t, fn_to_fp_ratio) for t in grid],
                     index=grid, name="cost")


def cost_optimal_threshold(y_true, proba, fn_to_fp_ratio):
    """Threshold with the lowest average cost."""
    return float(cost_curve(y_true, proba, fn_to_fp_ratio).idxmin())


def f1_optimal_threshold(y_true, proba):
    """Threshold maximising F1 of the default class."""
    scores = [f1_score(y_true, proba >= t, zero_division=0) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(scores))])


def policy_row(label, y_true, proba, threshold, fn_to_fp_ratio):
    """Confusion-based summary of rejecting every applicant with proba >= threshold."""
    tn, fp, fn, tp = confusion_counts(y_true, proba, threshold)
    n = tn + fp + fn + tp
    return {"policy": label, "threshold": threshold,
            "recall (defaults caught)": tp / (tp + fn),
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "good borrowers rejected": fp / (fp + tn),
            "rejection rate": (tp + fp) / n,
            "missed defaults (FN)": fn, "wrongly rejected (FP)": fp,
            "cost per applicant": (fn_to_fp_ratio * fn + fp) / n}


def policy_table(y_true, proba, thresholds, fn_to_fp_ratio):
    """Compare named thresholds with the "approve everybody" baseline."""
    rows = [policy_row("Approve everybody", y_true, proba, 1.01, fn_to_fp_ratio)]
    rows += [policy_row(label, y_true, proba, t, fn_to_fp_ratio)
             for label, t in thresholds.items()]
    table = pd.DataFrame(rows).set_index("policy")
    table["cost reduction vs approve-all"] = 1 - (
        table["cost per applicant"] / table.loc["Approve everybody", "cost per applicant"])
    return table


def sensitivity_table(y_oof, p_oof, y_test, p_test, ratios):
    """How the best threshold and its test performance move with the FN:FP cost ratio."""
    rows = []
    for ratio in ratios:
        threshold = cost_optimal_threshold(y_oof, p_oof, ratio)
        tn, fp, fn, tp = confusion_counts(y_test, p_test, threshold)
        n = len(y_test)
        baseline = ratio * np.mean(y_test)
        rows.append({"FN:FP ratio": ratio, "theory 1/(1+r)": 1 / (1 + ratio),
                     "threshold chosen on CV": threshold,
                     "recall": tp / (tp + fn), "rejection rate": (tp + fp) / n,
                     "cost reduction vs approve-all": 1 - ((ratio * fn + fp) / n) / baseline})
    return pd.DataFrame(rows)


def dollar_comparison(y_test, p_test, amount, rate_pct, cfg_costs, threshold_global):
    """Loan-level money view: total loss of simple policies and of a per-loan rule.

    A missed default loses ``loss_given_default * amount``; a wrongly rejected good
    loan loses ``margin_years`` of interest. Rejecting when p * loss > (1 - p) * gain
    gives a different threshold for every loan.
    """
    y_test = np.asarray(y_test)
    loss_if_default = cfg_costs["loss_given_default"] * np.asarray(amount, dtype=float)
    gain_if_good = (cfg_costs["margin_years"] * np.asarray(rate_pct) / 100
                    * np.asarray(amount, dtype=float))

    def total(reject):
        missed = loss_if_default[(~reject) & (y_test == 1)].sum()
        refused = gain_if_good[reject & (y_test == 0)].sum()
        return missed + refused, missed, refused

    loan_threshold = gain_if_good / (gain_if_good + loss_if_default)
    policies = {"Approve everybody": np.zeros(len(y_test), dtype=bool),
                f"One threshold ({threshold_global:.2f})": p_test >= threshold_global,
                "Per-loan threshold": p_test >= loan_threshold}
    rows = []
    for label, reject in policies.items():
        cost, missed, refused = total(reject)
        rows.append({"policy": label, "total cost": cost, "lost to defaults": missed,
                     "lost interest on rejected good loans": refused,
                     "rejection rate": reject.mean()})
    table = pd.DataFrame(rows).set_index("policy")
    table["cost reduction vs approve-all"] = 1 - table["total cost"] / table.loc["Approve everybody", "total cost"]
    return table


def dollar_optimal_threshold(y_true, proba, amount, rate_pct, cfg_costs):
    """Best single threshold in money terms, chosen on (out-of-fold) training data."""
    y_true = np.asarray(y_true)
    loss_if_default = cfg_costs["loss_given_default"] * np.asarray(amount, dtype=float)
    gain_if_good = (cfg_costs["margin_years"] * np.asarray(rate_pct) / 100
                    * np.asarray(amount, dtype=float))
    totals = []
    for t in THRESHOLD_GRID:
        reject = proba >= t
        totals.append(loss_if_default[(~reject) & (y_true == 1)].sum()
                      + gain_if_good[reject & (y_true == 0)].sum())
    return float(THRESHOLD_GRID[int(np.argmin(totals))])


# ---------------------------------------------------------------- fairness check
def group_report(groups, y_true, proba, threshold):
    """Default rate, rejection rate, recall and good-borrower rejection per group."""
    frame = pd.DataFrame({"group": np.asarray(groups), "y": np.asarray(y_true),
                          "reject": proba >= threshold})
    rows = []
    for name, part in frame.groupby("group", observed=True):
        defaults, good = part[part["y"] == 1], part[part["y"] == 0]
        rows.append({"group": name, "n": len(part), "default rate": part["y"].mean(),
                     "rejection rate": part["reject"].mean(),
                     "recall": defaults["reject"].mean() if len(defaults) else np.nan,
                     "good borrowers rejected": good["reject"].mean() if len(good) else np.nan})
    return pd.DataFrame(rows).set_index("group")


# ---------------------------------------------------------------- interpretation
def logistic_coefficients(pipeline):
    """Standardised logistic-regression coefficients (log-odds per 1 s.d. / per dummy)."""
    names = pipeline.named_steps["encode"].get_feature_names_out()
    coef = pipeline.named_steps["model"].coef_[0]
    return pd.Series(coef, index=names, name="coefficient").sort_values()


def permutation_table(pipeline, X, y, repeats, seed, n_jobs=1):
    """Drop in ROC-AUC when one raw input column is shuffled (works on any model)."""
    result = permutation_importance(pipeline, X, y, scoring="roc_auc",
                                    n_repeats=repeats, random_state=seed, n_jobs=n_jobs)
    return (pd.DataFrame({"importance": result.importances_mean,
                          "std": result.importances_std}, index=X.columns)
            .sort_values("importance", ascending=False))


def roc_points(y_true, proba):
    """FPR/TPR arrays for plotting."""
    fpr, tpr, _ = roc_curve(y_true, proba)
    return fpr, tpr


def pr_points(y_true, proba):
    """Precision/recall arrays for plotting."""
    precision, recall, _ = precision_recall_curve(y_true, proba)
    return recall, precision
