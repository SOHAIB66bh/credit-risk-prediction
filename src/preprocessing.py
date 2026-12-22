"""Preprocessing and representation pipeline.

Everything that learns from data (medians, grade -> interest-rate lookup,
winsorising bounds, scaling statistics) is fitted on the training folds only,
so the transformers can sit inside a scikit-learn Pipeline and be
cross-validated without leakage.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

GRADES = list("ABCDEFG")                      # ordered best -> worst
WINSOR_COLUMNS = ["person_age", "person_income", "person_emp_length",
                  "cb_person_cred_hist_length"]
NUMERIC_COLUMNS = ["person_age", "person_income", "person_emp_length", "loan_amnt",
                   "loan_int_rate", "loan_percent_income",
                   "cb_person_cred_hist_length", "grade_ord"]
CATEGORICAL_COLUMNS = ["person_home_ownership", "loan_intent"]


class CreditPrep(BaseEstimator, TransformerMixin):
    """Cleaning, imputation, outlier handling and encoding of ordinal/binary fields.

    Each step has a switch so that its effect can be measured (ablation study).

    Parameters
    ----------
    clean : set impossible ages / employment lengths to missing.
    winsorize : clip selected columns to training quantiles.
    log : log-transform the heavily right-skewed income and loan amount.
    group_impute : impute a missing interest rate with the median of its loan grade
        (otherwise the global median).
    indicators : add 0/1 flags telling that employment length / rate was missing.
    burden_flag : add ``high_burden`` = loan_percent_income above ``burden_cutoff``.
        EDA on the training set shows a step (not a slope) in default risk there,
        which a linear model cannot represent from the raw ratio.
    renter_interaction : add ``rent_x_high_burden`` (renter AND high burden).
    max_age, max_employment_years, min_working_age : plausibility limits.
    winsor_quantiles : (low, high) quantiles used by the winsoriser.
    """

    def __init__(self, clean=True, winsorize=True, log=True, group_impute=True,
                 indicators=True, burden_flag=True, renter_interaction=True,
                 burden_cutoff=0.30, max_age=100, max_employment_years=60,
                 min_working_age=14, winsor_quantiles=(0.005, 0.995)):
        self.clean = clean
        self.winsorize = winsorize
        self.log = log
        self.group_impute = group_impute
        self.indicators = indicators
        self.burden_flag = burden_flag
        self.renter_interaction = renter_interaction
        self.burden_cutoff = burden_cutoff
        self.max_age = max_age
        self.max_employment_years = max_employment_years
        self.min_working_age = min_working_age
        self.winsor_quantiles = winsor_quantiles

    def _mask_impossible_values(self, X):
        X = X.copy()
        if self.clean:
            X.loc[X["person_age"] > self.max_age, "person_age"] = np.nan
            impossible_employment = (
                (X["person_emp_length"] > self.max_employment_years)
                | (X["person_emp_length"] > X["person_age"] - self.min_working_age))
            X.loc[impossible_employment, "person_emp_length"] = np.nan
        return X

    def fit(self, X, y=None):
        X = self._mask_impossible_values(X)
        self.age_median_ = X["person_age"].median()
        self.employment_median_ = X["person_emp_length"].median()
        self.rate_median_ = X["loan_int_rate"].median()
        self.rate_by_grade_ = X.groupby("loan_grade")["loan_int_rate"].median()
        low, high = self.winsor_quantiles
        filled = X.assign(person_age=X["person_age"].fillna(self.age_median_),
                          person_emp_length=X["person_emp_length"].fillna(self.employment_median_))
        self.bounds_ = ({c: (filled[c].quantile(low), filled[c].quantile(high))
                         for c in WINSOR_COLUMNS} if self.winsorize else {})
        return self

    def transform(self, X):
        X = self._mask_impossible_values(X)
        if self.indicators:
            X["emp_missing"] = X["person_emp_length"].isna().astype(int)
            X["rate_missing"] = X["loan_int_rate"].isna().astype(int)
        X["person_age"] = X["person_age"].fillna(self.age_median_)
        X["person_emp_length"] = X["person_emp_length"].fillna(self.employment_median_)
        if self.group_impute:
            X["loan_int_rate"] = X["loan_int_rate"].fillna(
                X["loan_grade"].map(self.rate_by_grade_))
        X["loan_int_rate"] = X["loan_int_rate"].fillna(self.rate_median_)
        for column, (low, high) in self.bounds_.items():
                X[column] = X[column].astype(float).clip(low, high)
        if self.log:
            X["person_income"] = np.log1p(X["person_income"])
            X["loan_amnt"] = np.log1p(X["loan_amnt"])
        if self.burden_flag:
            X["high_burden"] = (X["loan_percent_income"] > self.burden_cutoff).astype(int)
            if self.renter_interaction:
                X["rent_x_high_burden"] = ((X["person_home_ownership"] == "RENT")
                                           & (X["high_burden"] == 1)).astype(int)
        X["default_on_file"] = (X["cb_person_default_on_file"] == "Y").astype(int)
        # The grade is ordinal (A < B < ... < G), so an integer code keeps its order.
        X["grade_ord"] = X["loan_grade"].map({g: i for i, g in enumerate(GRADES)})
        return X.drop(columns=["cb_person_default_on_file", "loan_grade"])


def build_preprocessor(prep_cfg, cleaning_cfg):
    """Return the preprocessing Pipeline: CreditPrep -> scale/one-hot encode.

    ``prep_cfg`` holds the on/off flags (see ``configs/config.yaml``).
    """
    prep = CreditPrep(
        clean=prep_cfg["clean"], winsorize=prep_cfg["winsorize"], log=prep_cfg["log"],
        group_impute=prep_cfg["group_impute"], indicators=prep_cfg["indicators"],
        burden_flag=prep_cfg["burden_flag"],
        renter_interaction=prep_cfg["renter_interaction"],
        burden_cutoff=prep_cfg["burden_cutoff"],
        max_age=cleaning_cfg["max_age"],
        max_employment_years=cleaning_cfg["max_employment_years"],
        min_working_age=cleaning_cfg["min_working_age"],
        winsor_quantiles=tuple(prep_cfg["winsor_quantiles"]))
    binary = ["default_on_file"]
    if prep_cfg["indicators"]:
        binary += ["emp_missing", "rate_missing"]
    if prep_cfg["burden_flag"]:
        binary.append("high_burden")
        if prep_cfg["renter_interaction"]:
            binary.append("rent_x_high_burden")
    encoder = ColumnTransformer(
        [("num", StandardScaler(), NUMERIC_COLUMNS),
         # drop="first" removes the redundant dummy: needed for QDA/LDA stability
         # and makes the logistic-regression coefficients identifiable.
         ("cat", OneHotEncoder(drop="first", handle_unknown="ignore",
                               sparse_output=False), CATEGORICAL_COLUMNS),
         ("bin", "passthrough", binary)],
        verbose_feature_names_out=False)
    encoder.set_output(transform="pandas")
    return Pipeline([("prep", prep), ("encode", encoder)])
