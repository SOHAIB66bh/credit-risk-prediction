"""Training entry point: load data -> preprocess -> train -> evaluate -> save.

Usage:  python main.py [--config configs/config.yaml]
"""
import argparse

import pandas as pd

from src import data, evaluate, plots, train
from src.utils import get_logger, load_config, resolve, save_json, set_seed
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate

log = get_logger()


def parse_args():
    parser = argparse.ArgumentParser(description="Train the credit-risk model.")
    parser.add_argument("--config", default="configs/config.yaml")
    return parser.parse_args()


def main():
    cfg = load_config(parse_args().config)
    set_seed(cfg["seed"])
    figures, tables = resolve(cfg["paths"]["figures_dir"]), resolve(cfg["paths"]["tables_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    ratio = cfg["costs"]["fn_to_fp_ratio"]
    results = {}

    # 1. Data ---------------------------------------------------------------
    raw = data.load_raw_data(resolve(cfg["paths"]["raw_data"]))
    results["audit"] = data.audit(raw, cfg["cleaning"])
    log.info("Loaded %d rows. Audit: %s", len(raw), results["audit"])
    frame = data.remove_duplicates(raw) if cfg["data"]["drop_duplicates"] else raw
    X_train, X_test, y_train, y_test = data.split_data(
        frame, cfg["data"]["target"], cfg["data"]["test_size"], cfg["seed"])
    results["split"] = {"train": len(X_train), "test": len(X_test),
                        "default_rate_train": float(y_train.mean()),
                        "default_rate_test": float(y_test.mean())}
    eda_train = X_train.copy()
    eda_train[cfg["data"]["target"]] = y_train

    plots.plot_eda(
        eda_train,
        cfg["data"]["target"],
        figures
    )
    # Baseline evaluation
    baseline = DummyClassifier(strategy="prior")

    cv = train.make_cv(
    cfg["model_selection"]["cv_folds"],
    cfg["seed"]
)

    baseline_scores = cross_validate(
        baseline,
        X_train,
        y_train,
        cv=cv,
     scoring={
        "accuracy": "accuracy",
        "recall": "recall",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "neg_log_loss": "neg_log_loss"
     }
    )

    results["baseline_cv"] = {
    "accuracy": float(baseline_scores["test_accuracy"].mean()),
    "recall": float(baseline_scores["test_recall"].mean()),
    "roc_auc": float(baseline_scores["test_roc_auc"].mean()),
    "pr_auc": float(baseline_scores["test_average_precision"].mean()),
    "log_loss": float(-baseline_scores["test_neg_log_loss"].mean())
}

    log.info("Baseline results: %s", results["baseline_cv"])

    
    # 2. Preprocessing ablation (training set only) --------------------------
    log.info("Preprocessing ablation ...")
    ablation = train.run_preprocessing_ablation(X_train, y_train, cfg)
    ablation.to_csv(tables / "ablation.csv", index=False)
    plots.plot_ablation(ablation, figures)

    # 3. Model search and selection (training set only) ----------------------
    log.info("Model search ...")
    searches, table = train.search_models(X_train, y_train, cfg, log)
    selected = train.select_model(table, cfg["model_selection"]["one_std_error_rule"])
    table.to_csv(tables / "model_comparison.csv", index=False)
    plots.plot_model_comparison(table, selected, figures)
    log.info("Selected model: %s", selected)
    final = searches[selected].best_estimator_
    benchmark_name = cfg["interpretable_model"]
    benchmark = searches[benchmark_name].best_estimator_

    # 4. Thresholds chosen on out-of-fold training predictions ---------------
    oof = train.out_of_fold_probabilities(final, X_train, y_train, cfg)
    thresholds = {
        "Default 0.5": 0.5,
        "F1-optimal": evaluate.f1_optimal_threshold(y_train, oof),
        f"Cost-optimal (r={ratio})": evaluate.cost_optimal_threshold(y_train, oof, ratio)}
    chosen_threshold = thresholds[f"Cost-optimal (r={ratio})"]

    # 5. One-time evaluation on the held-out test set ------------------------
    p_final = final.predict_proba(X_test)[:, 1]
    p_bench = benchmark.predict_proba(X_test)[:, 1]
    results["test_final"] = evaluate.ranking_metrics(y_test, p_final)
    results["test_final"]["auc_95ci"] = evaluate.bootstrap_auc_interval(
        y_test, p_final, cfg["evaluation"]["bootstrap_resamples"], cfg["seed"])
    results["test_benchmark"] = evaluate.ranking_metrics(y_test, p_bench)
    results["selected_model"] = {"name": selected,
                                 "params": table.set_index("model").loc[selected, "best_params"]}
    plots.plot_test_performance(
        y_test, {f"{selected.replace('_', ' ')} (final)": p_final,
                 f"{benchmark_name.replace('_', ' ')}": p_bench}, figures)

    policies = evaluate.policy_table(y_test, p_final, thresholds, ratio)
    policies.to_csv(tables / "policies_test.csv")
    sensitivity = evaluate.sensitivity_table(
        y_train, oof, y_test, p_final, cfg["costs"]["sensitivity_ratios"])
    sensitivity.to_csv(tables / "cost_sensitivity.csv", index=False)
    plots.plot_costs(evaluate.cost_curve(y_train, oof, ratio), thresholds, sensitivity, figures)
    results["thresholds"] = thresholds

    # Loan-level dollar view (rates imputed by the fitted preprocessing).
    rate_train = final.named_steps["prep"].transform(X_train)["loan_int_rate"]
    rate_test = final.named_steps["prep"].transform(X_test)["loan_int_rate"]
    dollar_threshold = evaluate.dollar_optimal_threshold(
        y_train, oof, X_train["loan_amnt"], rate_train, cfg["costs"])
    dollars = evaluate.dollar_comparison(
        y_test, p_final, X_test["loan_amnt"], rate_test, cfg["costs"], dollar_threshold)
    dollars.to_csv(tables / "dollar_costs_test.csv")
    results["dollar_threshold"] = dollar_threshold

    # 6. Interpretation and group check --------------------------------------
    coefficients = evaluate.logistic_coefficients(benchmark)
    permutation = evaluate.permutation_table(
        final, X_test, y_test, cfg["evaluation"]["permutation_repeats"], cfg["seed"],
        cfg["model_selection"]["n_jobs"])
    coefficients.to_csv(tables / "logistic_coefficients.csv")
    permutation.to_csv(tables / "permutation_importance.csv")
    plots.plot_interpretation(coefficients, permutation, figures)

    age_bands = pd.cut(X_test["person_age"], cfg["evaluation"]["age_bands"])
    evaluate.group_report(age_bands, y_test, p_final, chosen_threshold).to_csv(
        tables / "group_age.csv")
    evaluate.group_report(X_test["person_home_ownership"], y_test, p_final,
                          chosen_threshold).to_csv(tables / "group_home.csv")

    # 7. Save ----------------------------------------------------------------
    train.save_artifact(resolve(cfg["paths"]["model"]), pipeline=final,
                        model_name=selected, threshold=chosen_threshold,
                        fn_to_fp_ratio=ratio, config=cfg)
    save_json(results, resolve(cfg["paths"]["metrics"]))
    log.info("Test ROC-AUC %.4f | threshold %.2f | model saved to %s",
             results["test_final"]["roc_auc"], chosen_threshold, cfg["paths"]["model"])


if __name__ == "__main__":
    main()
