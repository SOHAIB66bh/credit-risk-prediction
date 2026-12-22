"""Figures used in the report and the slides (static PNG files)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import evaluate

BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#b8b8b8", "#191919"
MUTED = "#666666"

_BASE_SIZES = {"axes.titlesize": 10.5, "axes.labelsize": 9, "xtick.labelsize": 8.5,
               "ytick.labelsize": 8.5, "legend.fontsize": 8.5}
SCALE = 1.0

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#cccccc",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "font.family": "DejaVu Sans"})


def set_font_scale(scale):
    """Enlarge every font of the figures (used to make slide-sized versions)."""
    global SCALE
    SCALE = scale
    plt.rcParams.update({k: v * scale for k, v in _BASE_SIZES.items()})


set_font_scale(1.0)


def _save(fig, directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_eda(df, target, directory):
    """Four panels showing why each preprocessing choice is needed."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    ax = axes[0, 0]
    by_grade = df.groupby("loan_grade")[target].mean()
    ax.bar(by_grade.index, by_grade.values * 100, color=BLUE, width=0.65)
    ax.set(title="Default rate by loan grade", ylabel="% of loans in default")

    ax = axes[0, 1]
    labels, values, colors = [], [], []
    for column, name in [("person_emp_length", "Employment\nlength"),
                         ("loan_int_rate", "Interest\nrate")]:
        for missing, tag in [(False, "present"), (True, "missing")]:
            labels.append(f"{name}\n{tag}")
            values.append(df.loc[df[column].isna() == missing, target].mean() * 100)
            colors.append(ORANGE if missing else GREY)
    ax.bar(range(4), values, color=colors, width=0.65)
    ax.set_xticks(range(4), labels, fontsize=8 * SCALE)
    ax.set(title="Missing values and default", ylabel="% of loans in default")

    ax = axes[1, 0]
    bins = pd.qcut(df["loan_percent_income"], 10, duplicates="drop")
    by_burden = df.groupby(bins, observed=True)[target].mean() * 100
    ax.plot(range(len(by_burden)), by_burden.values, color=BLUE, lw=2, marker="o", ms=5)
    ax.set_xticks(range(len(by_burden)), [f"{i.right:.2f}" for i in by_burden.index],
                  rotation=45, fontsize=8 * SCALE)
    ax.set(title="Default rate by loan / income decile",
           xlabel="upper bound of the decile", ylabel="% of loans in default")

    ax = axes[1, 1]
    owners = ["MORTGAGE", "OWN", "RENT"]
    high = df["loan_percent_income"] > 0.30
    width = 0.36
    for offset, (flag, label, color) in enumerate([(False, "loan <= 30% of income", GREY),
                                                   (True, "loan > 30% of income", ORANGE)]):
        rates = [df.loc[(df["person_home_ownership"] == o) & (high == flag), target].mean() * 100
                 for o in owners]
        ax.bar(np.arange(3) + (offset - 0.5) * width, rates, width * 0.92, color=color,
               label=label)
    ax.set_xticks(range(3), owners)
    ax.set(title="Burden above 30%: renters all default", ylabel="% of loans in default")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, directory, "fig1_eda")


def plot_ablation(ablation, directory):
    """Cross-validated ROC-AUC and log-loss as preprocessing steps are added."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    colors = {"logistic_regression": BLUE, "random_forest": ORANGE}
    steps = list(dict.fromkeys(ablation["step"]))
    for ax, metric, title in [(axes[0], "roc_auc", "CV ROC-AUC (higher is better)"),
                              (axes[1], "log_loss", "CV log-loss (lower is better)")]:
        for model, part in ablation.groupby("model", sort=False):
            ax.plot(range(len(steps)), part[metric].values, marker="o", lw=2,
                    color=colors.get(model, AQUA),
                    label=model.replace("_", " "))
        ax.set_xticks(range(len(steps)), [s.split(".")[0] for s in steps])
        ax.set(title=title, xlabel="preprocessing step (cumulative, see table)")
        ax.legend()
    fig.tight_layout()
    _save(fig, directory, "fig2_ablation")


def plot_model_comparison(table, selected, directory):
    """Cross-validated comparison of all course models."""
    table = table.sort_values("log_loss", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    colors = [ORANGE if m == selected else BLUE for m in table["model"]]
    labels = [m.replace("_", " ") for m in table["model"]]
    axes[0].barh(labels, table["log_loss"], xerr=table["log_loss_se"], color=colors,
                 height=0.62, ecolor=MUTED)
    axes[0].set(title="CV log-loss (lower is better)")
    axes[1].barh(labels, table["roc_auc"], color=colors, height=0.62)
    axes[1].set(title="CV ROC-AUC (higher is better)", xlim=(0.5, 1))
    fig.tight_layout()
    _save(fig, directory, "fig3_models")


def plot_test_performance(y_test, probas, directory):
    """ROC, precision-recall and reliability curves on the held-out test set."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    palette = [ORANGE, BLUE, AQUA]
    for (label, proba), color in zip(probas.items(), palette):
        fpr, tpr = evaluate.roc_points(y_test, proba)
        axes[0].plot(fpr, tpr, color=color, lw=2, label=label)
        recall, precision = evaluate.pr_points(y_test, proba)
        axes[1].plot(recall, precision, color=color, lw=2, label=label)
        rel = evaluate.reliability_table(y_test, proba)
        axes[2].plot(rel["predicted"], rel["observed"], color=color, lw=2, marker="o",
                     ms=4, label=label)
    axes[0].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    axes[0].set(title="ROC curve", xlabel="false positive rate", ylabel="true positive rate")
    axes[0].legend(loc="lower right")
    axes[1].axhline(np.mean(y_test), color=GREY, ls="--", lw=1)
    axes[1].set(title="Precision-recall curve", xlabel="recall", ylabel="precision")
    axes[2].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
    axes[2].set(title="Calibration (10 equal-count bins)", xlabel="mean predicted probability",
                ylabel="observed default rate")
    fig.tight_layout()
    _save(fig, directory, "fig4_test_performance")


def plot_costs(cost_curve_series, markers, sensitivity, directory):
    """Cost curve with the chosen thresholds, and threshold vs cost ratio."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    axes[0].plot(cost_curve_series.index, cost_curve_series.values, color=BLUE, lw=2)
    top = cost_curve_series.max()
    for (label, threshold), color, height in zip(markers.items(), [GREY, AQUA, ORANGE],
                                                 [0.97, 0.82, 0.67]):
        axes[0].axvline(threshold, color=color, lw=1.5, ls="--")
        axes[0].text(threshold + 0.015, top * height, f"{label.split(' (')[0]}\nt = {threshold:.2f}",
                     fontsize=7.5 * SCALE, va="top", color=INK)
    axes[0].set(title="Cost vs decision threshold",
                xlabel="reject if predicted default probability >= t",
                ylabel="cost per applicant (FP = 1)")
    axes[1].plot(sensitivity["FN:FP ratio"], sensitivity["threshold chosen on CV"],
                 color=ORANGE, lw=2, marker="o", label="chosen on CV data")
    axes[1].plot(sensitivity["FN:FP ratio"], sensitivity["theory 1/(1+r)"], color=BLUE,
                 lw=2, ls="--", label="theory 1/(1+r)")
    axes[1].set(title="Best threshold vs cost ratio", xlabel="FN : FP cost ratio r",
                ylabel="best threshold")
    axes[1].legend()
    fig.tight_layout()
    _save(fig, directory, "fig5_costs")


def plot_interpretation(coefficients, permutation, directory):
    """Logistic-regression coefficients and permutation importance of the final model."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    top = pd.concat([coefficients.head(6), coefficients.tail(6)]).drop_duplicates()
    limit = 3.0  # near-separating dummies would otherwise flatten every other bar
    axes[0].barh(top.index, top.values.clip(-limit, limit),
                 color=[ORANGE if v > 0 else BLUE for v in top.values], height=0.65)
    for position, value in enumerate(top.values):
        if abs(value) > limit:
            axes[0].text(limit - 0.1, position, f"{value:.1f} (clipped)", ha="right",
                         va="center", fontsize=7.5 * SCALE, color="white")
    axes[0].axvline(0, color=MUTED, lw=0.8)
    axes[0].set(title="Logistic regression coefficients",
                xlabel="standardised coefficient (orange raises risk)")
    perm = permutation.head(10).iloc[::-1]
    axes[1].barh(perm.index, perm["importance"], xerr=perm["std"], color=BLUE, height=0.65,
                 ecolor=MUTED)
    axes[1].set(title="Random forest: permutation importance",
                xlabel="drop in test ROC-AUC when the column is shuffled")
    fig.tight_layout()
    _save(fig, directory, "fig6_interpretation")
