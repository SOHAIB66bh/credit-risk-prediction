# Credit Risk: Predicting Loan Default

## Project Overview

University: Université Internationale de Rabat (UIR)  
Program: Big Data / Artificial Intelligence  
Module: Machine Learning  
Academic Year: 2026–2027  
Subject 10: Credit Risk — Predicting Loan Default

This academic project develops a supervised binary classification
model to estimate loan default risk using historical borrower
profiles and loan characteristics.

The main objective is to investigate the impact of data preprocessing,
compare classification algorithms, and evaluate the costs of missed
defaults and incorrect rejections.

## Dataset

- Original observations: 32,581
- Observations after duplicate removal: 32,416
- Input features: 11
- Target variable: loan_status
- Class 0: Non-default
- Class 1: Default

The dataset contains numerical and categorical features,
missing values, duplicate records and anomalous observations.

## Machine Learning Workflow

1. Dataset loading and quality audit
2. Duplicate removal
3. Stratified 80/20 train-test splitting
4. Exploratory data analysis on training data
5. Preprocessing and feature engineering
6. Preprocessing ablation study
7. Dummy classifier baseline
8. Five-fold stratified cross-validation
9. Hyperparameter optimization using Grid Search
10. Model selection using cross-validation log-loss
11. Cost-sensitive threshold optimization
12. Held-out evaluation
13. Model interpretation
14. Model persistence and independent inference

## Preprocessing

The project investigates:

- Impossible-value handling
- Median imputation
- Loan-grade-based interest rate imputation
- Quantile-based winsorization
- Logarithmic transformations
- One-hot encoding
- Ordinal encoding
- Standardization
- Missing-value indicators
- Feature interactions

The ablation study compares preprocessing configurations
for Logistic Regression and Random Forest.

The final Random Forest uses a simpler preprocessing pipeline
without missing-value indicators or additional burden features,
as these provided negligible improvements after optimization.

## Implemented Models

- Dummy Classifier (baseline)
- Logistic Regression
- Linear Discriminant Analysis (LDA)
- Quadratic Discriminant Analysis (QDA)
- K-Nearest Neighbors (KNN)
- Decision Tree
- AdaBoost
- Random Forest

## Final Model

Random Forest was selected based on cross-validated log-loss.

| Hyperparameter | Value |
|---|---:|
| Number of estimators | 300 |
| Maximum depth | 12 |
| Maximum features | 0.5 |
| Minimum samples per leaf | 1 |
| Random seed | 42 |
| Classification threshold | 0.15 |

## Final Results

| Metric | Value |
|---|---:|
| Cross-validation ROC-AUC | 93.34% |
| Test ROC-AUC | 92.97% |
| Average precision | 88.47% |
| Accuracy at selected threshold | 87.85% |
| Default recall | 82.58% |
| Default precision | 68.40% |
| Default F1-score | 74.82% |
| Test log-loss | 0.2054 |

### Confusion Matrix

| Actual / Predicted | Non-default | Default |
|---|---:|---:|
| Non-default | 4525 | 541 |
| Default | 247 | 1171 |

## Cost-Sensitive Classification

The project assumes a hypothetical cost ratio of 5:1 between
a missed default and an incorrectly rejected good borrower.

The classification cost is calculated as:

Cost = 5 × FN + FP

The selected threshold was optimized using out-of-fold
training predictions.

| Threshold | Missed defaults | False positives | Total cost |
|---|---:|---:|---:|
| 0.50 | 396 | 18 | 1998 |
| 0.39 | 377 | 38 | 1923 |
| 0.15 | 247 | 541 | 1776 |

The selected threshold reduces the hypothetical classification
cost despite increasing the number of false positives.

## Model Interpretation

Permutation importance identifies the following as the
most influential features:

1. Loan-to-income ratio
2. Loan grade
3. Home ownership
4. Annual income
5. Loan purpose

Feature importance measures predictive contribution
and does not establish causality.

## Project Structure

    project/
    ├── app.py
    ├── main.py
    ├── test.py
    ├── README.md
    ├── requirements.txt
    ├── requirements-lock.txt
    ├── configs/
    │   └── config.yaml
    ├── data/
    │   ├── credit_risk_dataset.csv
    │   └── sample_applicants.csv
    ├── models/
    │   └── best_model.pkl
    ├── reports/
    │   ├── figures/
    │   ├── tables/
    │   └── metrics.json
    └── src/
        ├── data.py
        ├── preprocessing.py
        ├── model.py
        ├── train.py
        ├── evaluate.py
        ├── inference.py
        ├── plots.py
        └── utils.py

## Installation

The final implementation was executed using Python 3.11.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

## Train the Model

```powershell
python main.py
```

This executes the training, cross-validation, hyperparameter
optimization, threshold selection and evaluation pipeline.

The trained pipeline is saved in models/best_model.pkl.

## Independent Inference

```powershell
python test.py
```

To use another compatible demonstration CSV:

```powershell
python test.py --input data/sample_applicants.csv
```

The inference script does not retrain the model.

## Streamlit Application

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Open:

http://localhost:8501

The interface provides:

- Individual risk prediction
- Applicant input validation
- CSV batch prediction
- Prediction result export
- Model comparison
- Preprocessing ablation results
- Threshold and cost analysis

## Functional Testing

| Test | Result |
|---|---|
| Low-risk prediction | PASS |
| High-risk prediction | PASS |
| Invalid input detection | PASS |
| Example CSV download | PASS |
| Batch prediction | PASS |
| Prediction export | PASS |
| Evaluation dashboard | PASS |

## Limitations

- The dataset may contain unusually strong or deterministic
  relationships that limit real-world generalization.
- Financial costs are hypothetical assumptions.
- The held-out dataset was inspected during project development;
  final results are not a completely fresh independent assessment.
- Prediction probabilities are estimates, not guaranteed outcomes.
- Feature availability and dataset representativeness require
  further investigation before any real-world use.
- Further external validation and fairness assessment are necessary.

## Disclaimer

This project is intended exclusively for academic purposes.
It must not be used to make real lending decisions.