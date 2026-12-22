"""Model definitions from the Machine Learning course."""

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis
)
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_preprocessor


MODEL_CLASSES = {
    "logistic_regression": LogisticRegression,
    "lda": LinearDiscriminantAnalysis,
    "qda": QuadraticDiscriminantAnalysis,
    "knn": KNeighborsClassifier,
    "decision_tree": DecisionTreeClassifier,
    "adaboost": AdaBoostClassifier,
    "random_forest": RandomForestClassifier,
}

SEEDED = {
    "logistic_regression",
    "decision_tree",
    "adaboost",
    "random_forest"
}


def build_classifier(name, seed, **params):
    """Instantiate the selected classifier."""

    if name in SEEDED:
        params.setdefault("random_state", seed)

    return MODEL_CLASSES[name](**params)


def build_pipeline(name, cfg, prep_cfg=None, **params):
    """Build the preprocessing and classification pipeline."""

    fixed = dict(
        cfg["models"].get(name, {}).get("fixed", {})
    )
    fixed.update(params)

    effective_prep = dict(
        cfg["preprocessing"] if prep_cfg is None else prep_cfg
    )

    if prep_cfg is None:
        effective_prep.update(
            cfg["models"].get(name, {}).get(
                "preprocessing_overrides", {}
            )
        )

    preprocessing = build_preprocessor(
        effective_prep,
        cfg["cleaning"]
    )

    classifier = build_classifier(
        name,
        cfg["seed"],
        **fixed
    )

    return Pipeline(
        preprocessing.steps + [("model", classifier)]
    )


def search_grid(name, cfg):
    """Return the hyperparameter search space."""

    space = cfg["models"][name]["search_space"]

    return {
        f"model__{key}": values
        for key, values in space.items()
    }