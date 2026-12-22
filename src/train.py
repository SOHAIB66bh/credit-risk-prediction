"""Training logic: preprocessing ablation, model search, model selection."""
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate)

from src.model import build_pipeline, search_grid

SCORING = {"neg_log_loss": "neg_log_loss", "roc_auc": "roc_auc",
           "average_precision": "average_precision"}


def make_cv(folds, seed):
    """Stratified K-fold (stratified because only ~22% of loans default)."""
    return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)


def run_preprocessing_ablation(X, y, cfg):
    """Switch preprocessing steps on one after the other and measure the CV effect.

    Returns a DataFrame with one row per (model, step): ROC-AUC, PR-AUC, log-loss.
    """
    ablation = cfg["ablation"]
    cv = make_cv(ablation["cv_folds"], cfg["seed"])
    rows = []
    for model_name, params in ablation["models"].items():
        prep_cfg = dict(cfg["preprocessing"])
        for step in ablation["steps"]:
            prep_cfg.update({k: v for k, v in step.items() if k != "name"})
            pipeline = build_pipeline(model_name, cfg, prep_cfg=prep_cfg, **params)
            scores = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING,
                                    n_jobs=cfg["model_selection"]["n_jobs"])
            rows.append({"model": model_name, "step": step["name"],
                         "roc_auc": scores["test_roc_auc"].mean(),
                         "pr_auc": scores["test_average_precision"].mean(),
                         "log_loss": -scores["test_neg_log_loss"].mean()})
    return pd.DataFrame(rows)


def search_models(X, y, cfg, logger=None):
    """Grid-search every model of the config on the training set.

    Returns ``(searches, table)``: the fitted GridSearchCV objects (refit on the
    full training set with the best parameters) and a summary table.
    """
    selection = cfg["model_selection"]
    cv = make_cv(selection["cv_folds"], cfg["seed"])
    searches, rows = {}, []
    for name, spec in cfg["models"].items():
        search = GridSearchCV(build_pipeline(name, cfg), search_grid(name, cfg),
                              scoring=SCORING, refit=selection["scoring"], cv=cv,
                              n_jobs=selection["n_jobs"])
        search.fit(X, y)
        best = search.best_index_
        res = search.cv_results_
        rows.append({
            "model": name, "complexity": spec["complexity"],
            "log_loss": -res["mean_test_neg_log_loss"][best],
            "log_loss_se": res["std_test_neg_log_loss"][best] / np.sqrt(selection["cv_folds"]),
            "roc_auc": res["mean_test_roc_auc"][best],
            "pr_auc": res["mean_test_average_precision"][best],
            "n_candidates": len(res["params"]),
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()}})
        searches[name] = search
        if logger:
            logger.info("  %-20s log-loss %.4f  AUC %.4f  %s", name,
                        rows[-1]["log_loss"], rows[-1]["roc_auc"], rows[-1]["best_params"])
    return searches, pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def select_model(table, use_one_std_error_rule=True):
    """Pick the final model name.

    With the one-standard-error rule, take the simplest model (lowest
    ``complexity``) whose CV log-loss is within one standard error of the best.
    """
    best = table.iloc[0]
    if not use_one_std_error_rule:
        return best["model"]
    close = table[table["log_loss"] <= best["log_loss"] + best["log_loss_se"]]
    return close.sort_values("complexity").iloc[0]["model"]


def out_of_fold_probabilities(pipeline, X, y, cfg):
    """Default probabilities for each training row from a model that did not see it.

    Used to choose decision thresholds without touching the test set.
    """
    cv = make_cv(cfg["model_selection"]["cv_folds"], cfg["seed"])
    return cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba",
                             n_jobs=cfg["model_selection"]["n_jobs"])[:, 1]


def save_artifact(path, **content):
    """Persist the model together with what is needed to use it correctly."""
    content["library_versions"] = {"python": platform.python_version(),
                                   "scikit-learn": sklearn.__version__,
                                   "pandas": pd.__version__, "numpy": np.__version__}
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(content, path)
