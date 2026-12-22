import json

import pandas as pd
import streamlit as st

from src.inference import load_artifact, score_applicants
from src.utils import resolve


st.set_page_config(
    page_title="Credit Risk Analysis",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def get_model():
    return load_artifact(resolve("models/best_model.pkl"))


artifact = get_model()
threshold = artifact["threshold"]

st.title("Credit Risk Analysis")
st.caption(
    "Academic Machine Learning project | UIR | 2026–2027"
)

st.info(
    "Educational demonstration using simulated applicants. "
    "Not intended for real lending decisions."
)

c1, c2, c3 = st.columns(3)

c1.metric("Model", artifact["model_name"].replace("_", " ").title())
c2.metric("Decision threshold", f"{threshold:.2f}")
c3.metric("Cost ratio FN:FP", artifact["fn_to_fp_ratio"])

tab1, tab2, tab3 = st.tabs([
    "Individual Prediction",
    "Batch Prediction",
    "Model Evaluation"
])


# ==========================================
# INDIVIDUAL PREDICTION
# ==========================================

with tab1:

    st.subheader("Borrower and loan information")

    with st.form("applicant_form"):

        left, right = st.columns(2)

        with left:

            age = st.number_input(
                "Age", min_value=18, max_value=100, value=30
            )

            income = st.number_input(
                "Annual income", min_value=1, value=55000
            )

            home = st.selectbox(
                "Home ownership",
                ["RENT", "MORTGAGE", "OWN", "OTHER"]
            )

            employment = st.number_input(
                "Employment duration (years)",
                min_value=0,
                max_value=60,
                value=5
            )

            history = st.number_input(
                "Credit history duration",
                min_value=0,
                max_value=80,
                value=5
            )

        with right:

            intent = st.selectbox(
                "Loan purpose",
                [
                    "PERSONAL",
                    "EDUCATION",
                    "MEDICAL",
                    "VENTURE",
                    "HOMEIMPROVEMENT",
                    "DEBTCONSOLIDATION"
                ]
            )

            grade = st.selectbox(
                "Loan grade", list("ABCDEFG")
            )

            amount = st.number_input(
                "Loan amount",
                min_value=1,
                value=10000
            )

            rate = st.number_input(
                "Interest rate (%)",
                min_value=0.0,
                value=11.0
            )

            previous_default = st.selectbox(
                "Previous default", ["N", "Y"]
            )

        submitted = st.form_submit_button(
            "Analyze credit risk"
        )

    if submitted:

        applicant = pd.DataFrame([{
            "person_age": age,
            "person_income": income,
            "person_home_ownership": home,
            "person_emp_length": employment,
            "loan_intent": intent,
            "loan_grade": grade,
            "loan_amnt": amount,
            "loan_int_rate": rate,
            "loan_percent_income": round(amount / income, 2),
            "cb_person_default_on_file": previous_default,
            "cb_person_cred_hist_length": history
        }])

        result = score_applicants(
            artifact, applicant
        ).iloc[0]

        if result["decision"] == "REVIEW":

            st.warning(result["validation_message"])

        else:

            probability = result["default_probability"]

            st.metric(
                "Estimated default probability",
                f"{probability:.2%}"
            )

            st.progress(float(probability))

            if probability >= threshold:

                st.error(
                    "Higher predicted risk — above threshold"
                )

            else:

                st.success(
                    "Lower predicted risk — below threshold"
                )

            st.caption(
                "Model estimates do not guarantee actual outcomes."
            )


# ==========================================
# BATCH PREDICTION
# ==========================================

with tab2:

    st.subheader("Upload demonstration applicants")

    sample = resolve("data/sample_applicants.csv")

    st.download_button(
        "Download example CSV",
        data=sample.read_bytes(),
        file_name="sample_applicants.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            applicants = pd.read_csv(uploaded)
            scored = score_applicants(
                artifact, applicants
            )

            st.dataframe(
                scored,
                use_container_width=True
            )

            a, b, c = st.columns(3)

            a.metric("Applicants", len(scored))
            b.metric(
                "Higher risk",
                int((scored["decision"] == "REJECT").sum())
            )
            c.metric(
                "Requires review",
                int((scored["decision"] == "REVIEW").sum())
            )

            st.download_button(
                "Download results",
                scored.to_csv(index=False),
                file_name="prediction_results.csv",
                mime="text/csv"
            )

        except Exception as error:

            st.error(f"Unable to process CSV: {error}")


# ==========================================
# MODEL EVALUATION
# ==========================================

with tab3:

    st.subheader("Final model performance")

    metrics_path = resolve("reports/metrics.json")

    if metrics_path.exists():

        with open(
            metrics_path, encoding="utf-8"
        ) as file:

            metrics = json.load(file)

        final = metrics["test_final"]

        a, b, c = st.columns(3)

        a.metric("ROC-AUC", f"{final['roc_auc']:.2%}")
        b.metric("Average precision", f"{final['pr_auc']:.2%}")
        c.metric("Log-loss", f"{final['log_loss']:.4f}")

    st.subheader("Classifier comparison")

    comparison = pd.read_csv(
        resolve("reports/tables/model_comparison.csv")
    )

    st.dataframe(
        comparison,
        use_container_width=True
    )

    st.bar_chart(
        comparison.set_index("model")["roc_auc"]
    )

    st.subheader("Preprocessing ablation")

    ablation = pd.read_csv(
        resolve("reports/tables/ablation.csv")
    )

    st.dataframe(
        ablation,
        use_container_width=True
    )

    st.subheader("Threshold and cost comparison")

    policies = pd.read_csv(
        resolve("reports/tables/policies_test.csv")
    )

    st.dataframe(
        policies,
        use_container_width=True
    )