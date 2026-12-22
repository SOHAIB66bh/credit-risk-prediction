"""Independent inference demo: load the saved model
and score unseen applicants.

Usage:
    python test.py
    python test.py --input data/sample_applicants.csv

This script does not retrain the model.
"""

import argparse

import pandas as pd

from src.inference import load_artifact, score_applicants
from src.utils import resolve


def parse_args():
    parser = argparse.ArgumentParser(
        description="Score new loan applicants."
    )

    parser.add_argument(
        "--input",
        default="data/sample_applicants.csv"
    )

    parser.add_argument(
        "--model",
        default="models/best_model.pkl"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    artifact = load_artifact(resolve(args.model))
    applicants = pd.read_csv(resolve(args.input))

    scored = score_applicants(artifact, applicants)

    print("\n========== CREDIT RISK PREDICTION ==========")

    print(f"Model: {artifact['model_name']}")
    print(f"Threshold: {artifact['threshold']:.2f}")
    print(f"Cost ratio FN:FP = {artifact['fn_to_fp_ratio']}")

    print("\nAcademic demonstration results:\n")

    columns = (
        ["description"]
        if "description" in scored.columns
        else []
    )

    columns += [
        "person_age",
        "person_income",
        "loan_grade",
        "loan_amnt",
        "default_probability",
        "decision",
        "validation_message"
    ]

    print(
        scored[columns].to_string(
            index=False,
            float_format=lambda v: f"{v:,.3f}",
            na_rep="N/A"
        )
    )

    print("\n========== SUMMARY ==========")
    print(f"Total applicants: {len(scored)}")
    print(f"Approved: {(scored['decision'] == 'APPROVE').sum()}")
    print(f"Rejected: {(scored['decision'] == 'REJECT').sum()}")
    print(f"Requires review: {(scored['decision'] == 'REVIEW').sum()}")
    print("=============================")


if __name__ == "__main__":
    main()