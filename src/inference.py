"""Independent inference and applicant validation."""

import joblib
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length"
]

NUMERIC_COLUMNS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length"
]


def load_artifact(path):
    """Load the saved model pipeline and metadata."""
    return joblib.load(path)


def validate_applicant(row, artifact):
    """Validate applicant information before prediction."""

    errors = []
    cleaning = artifact["config"]["cleaning"]

    optional = ["person_emp_length", "loan_int_rate"]

    for column in NUMERIC_COLUMNS:
        value = row[column]

        if pd.isna(value):
            if column not in optional:
                errors.append(f"Missing {column}")
            continue

        try:
            if not np.isfinite(float(value)):
                errors.append(f"Invalid {column}")
        except (ValueError, TypeError):
            errors.append(f"Invalid {column}")

    if errors:
        return errors

    age = float(row["person_age"])
    income = float(row["person_income"])
    loan = float(row["loan_amnt"])
    ratio = float(row["loan_percent_income"])
    history = float(row["cb_person_cred_hist_length"])

    if not 18 <= age <= cleaning["max_age"]:
        errors.append("Invalid age")

    if income <= 0:
        errors.append("Income must be positive")

    if loan <= 0:
        errors.append("Loan amount must be positive")

    if ratio < 0:
        errors.append("Invalid loan-to-income ratio")

    if history < 0 or history > age:
        errors.append("Invalid credit history")

    employment = row["person_emp_length"]

    if not pd.isna(employment):
        employment = float(employment)

        if (
            employment < 0
            or employment > cleaning["max_employment_years"]
            or employment > age - cleaning["min_working_age"]
        ):
            errors.append("Invalid employment duration")

    rate = row["loan_int_rate"]

    if not pd.isna(rate) and float(rate) < 0:
        errors.append("Invalid interest rate")

    # Categories learned during training
    encoder = artifact["pipeline"].named_steps["encode"]
    categories = encoder.named_transformers_["cat"].categories_

    for column, allowed in zip(
        ["person_home_ownership", "loan_intent"],
        categories
    ):
        if row[column] not in allowed:
            errors.append(f"Unknown category: {column}")

    if row["loan_grade"] not in list("ABCDEFG"):
        errors.append("Invalid loan grade")

    if row["cb_person_default_on_file"] not in ["Y", "N"]:
        errors.append("Invalid previous-default value")

    return errors


def score_applicants(artifact, applicants):
    """Validate and score unseen applicants."""

    missing = [
        c for c in REQUIRED_COLUMNS
        if c not in applicants.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    result = applicants.copy().reset_index(drop=True)

    result["default_probability"] = np.nan
    result["decision"] = "REVIEW"
    result["validation_message"] = ""

    valid_indices = []

    for index, row in result.iterrows():
        errors = validate_applicant(row, artifact)

        if errors:
            result.loc[index, "validation_message"] = "; ".join(
                errors
            )
        else:
            valid_indices.append(index)
            result.loc[index, "validation_message"] = "Valid"

    if valid_indices:
        features = result.loc[
            valid_indices, REQUIRED_COLUMNS
        ].copy()

        for column in NUMERIC_COLUMNS:
            features[column] = pd.to_numeric(features[column])

        probabilities = artifact["pipeline"].predict_proba(
            features
        )[:, 1]

        result.loc[
            valid_indices, "default_probability"
        ] = probabilities

        result.loc[valid_indices, "decision"] = np.where(
            probabilities >= artifact["threshold"],
            "REJECT",
            "APPROVE"
        )

    return result