"""Data loading, auditing and splitting."""
import pandas as pd
from sklearn.model_selection import train_test_split


def load_raw_data(path):
    """Load the Credit Risk CSV file into a DataFrame."""
    return pd.read_csv(path)


def audit(df, cleaning_cfg):
    """Count the data-quality problems that motivate the preprocessing steps.

    Returns a dict with missing-value counts and the number of rows that break
    each plausibility rule defined in the config.
    """
    max_age = cleaning_cfg["max_age"]
    max_emp = cleaning_cfg["max_employment_years"]
    min_work_age = cleaning_cfg["min_working_age"]
    return {
        "rows": len(df),
        "missing": df.isna().sum()[lambda s: s > 0].to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "age_above_limit": int((df["person_age"] > max_age).sum()),
        "employment_above_limit": int((df["person_emp_length"] > max_emp).sum()),
        "employment_before_working_age": int(
            (df["person_emp_length"] > df["person_age"] - min_work_age).sum()),
        "income_above_1m": int((df["person_income"] > 1_000_000).sum()),
    }


def remove_duplicates(df):
    """Drop exact duplicate rows.

    Done before splitting: otherwise the same record could land in both the
    training and the test set and inflate the test score.
    """
    return df.drop_duplicates().reset_index(drop=True)


def split_data(df, target, test_size, seed):
    """Stratified train/test split; returns X_train, X_test, y_train, y_test."""
    features = df.drop(columns=target)
    labels = df[target]
    return train_test_split(features, labels, test_size=test_size,
                            stratify=labels, random_state=seed)
