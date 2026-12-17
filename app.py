
import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Hospital Readmission Risk",
    page_icon="🏥",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# Load model and configuration
@st.cache_resource
def load_artifacts():
    model = joblib.load(
        BASE_DIR / "models/readmission_model.joblib"
    )

    with open(BASE_DIR / "models/model_config.json") as f:
        config = json.load(f)

    with open(BASE_DIR / "models/input_schema.json") as f:
        schema = json.load(f)

    return model, config, schema


model, config, schema = load_artifacts()
threshold = config["decision_threshold"]

# Application header
st.title("🏥 Hospital Readmission Risk Assessment")

st.markdown(
    "A machine learning decision support prototype for "
    "prioritising post-discharge follow-up among diabetic patients."
)

st.warning(
    "Academic prototype only. Not validated for clinical use. "
    "Do not enter identifiable patient information."
)

# Sidebar
st.sidebar.header("Model Information")
st.sidebar.write("**Model:** XGBoost")
st.sidebar.write("**Prediction:** Readmission within 30 days")
st.sidebar.write("**Decision threshold:**", threshold)
st.sidebar.write("**Dataset:** Diabetes 130-US Hospitals")
st.sidebar.write("**Data period:** 1999–2008")

# Application tabs
tab1, tab2, tab3 = st.tabs([
    "Risk Assessment",
    "Model Performance",
    "About the Project"
])

# Input field helper
def input_field(feature):
    label = feature.replace("_", " ").title()

    if feature in schema["numerical_features"]:
        limits = schema["numerical_ranges"][feature]

        return st.number_input(
            label,
            min_value=limits["min"],
            max_value=limits["max"],
            value=limits["default"],
            step=1,
            key=feature
        )

    options = schema["categorical_options"][feature]

    return st.selectbox(
        label,
        options,
        index=None,
        placeholder="Select an option",
        key=feature
    )


# Risk assessment
with tab1:

    st.header("Patient Encounter Information")

    st.caption(
        "Enter hypothetical encounter information. "
        "Review all numerical values and categorical selections."
    )


    # Demonstration encounter loader
    st.subheader("Load a Demonstration Encounter")

    with open(BASE_DIR / "models/sample_cases.json") as f:
        sample_cases = json.load(f)

    selected_sample = st.selectbox(
        "Choose a hypothetical encounter",
        list(sample_cases.keys()),
        key="sample_selector"
    )

    if st.button("Load Sample Encounter"):
        for feature, value in sample_cases[selected_sample].items():
            st.session_state[feature] = value

        st.success("Sample encounter loaded successfully.")

    st.caption(
        "Load a verified hypothetical encounter for demonstration "
        "or manually enter your own hypothetical values."
    )

    st.divider()

    inputs = {}

    with st.form("assessment_form"):

        groups = {
            "Patient Demographics": [
                "race", "gender", "age"
            ],

            "Admission and Discharge": [
                "admission_type_id",
                "discharge_disposition_id",
                "admission_source_id",
                "time_in_hospital",
                "payer_code",
                "medical_specialty"
            ],

            "Previous Hospital Visits": [
                "number_outpatient",
                "number_emergency",
                "number_inpatient"
            ],

            "Clinical and Diagnostic Information": [
                "num_lab_procedures",
                "num_procedures",
                "num_medications",
                "number_diagnoses",
                "diag_1",
                "diag_2",
                "diag_3",
                "max_glu_serum",
                "A1Cresult"
            ],

            "Medication and Treatment": (
                schema["medication_columns"] +
                ["change", "diabetesMed"]
            )
        }

        for section, features in groups.items():

            with st.expander(section, expanded=True):

                columns = st.columns(3)

                for i, feature in enumerate(features):
                    with columns[i % 3]:
                        inputs[feature] = input_field(feature)

        submitted = st.form_submit_button(
            "Assess Readmission Risk",
            type="primary",
            use_container_width=True
        )

    if submitted:

        missing = [
            key for key, value in inputs.items()
            if value is None
        ]

        if missing:
            st.error(
                "Please complete all categorical fields: "
                + ", ".join(missing)
            )

        else:

            # Reproduce verified engineered features
            inputs["total_previous_visits"] = (
                inputs["number_outpatient"] +
                inputs["number_emergency"] +
                inputs["number_inpatient"]
            )

            inputs["previous_inpatient_flag"] = int(
                inputs["number_inpatient"] > 0
            )

            inputs["previous_emergency_flag"] = int(
                inputs["number_emergency"] > 0
            )

            inputs["active_medications"] = sum(
                inputs[col] in ["Steady", "Up", "Down"]
                for col in schema["medication_columns"]
            )

            inputs["medication_changes"] = sum(
                inputs[col] in ["Up", "Down"]
                for col in schema["medication_columns"]
            )

            # Match training feature order
            input_df = pd.DataFrame(
                [inputs],
                columns=schema["feature_names"]
            )

            # Generate prediction
            score = float(
                model.predict_proba(input_df)[0, 1]
            )

            flagged = score >= threshold

            st.divider()
            st.header("Readmission Risk Assessment")

            col1, col2, col3 = st.columns(3)

            col1.metric("Model Risk Score", f"{score:.3f}")

            col2.metric(
                "Decision Threshold",
                f"{threshold:.2f}"
            )

            col3.metric(
                "Follow-up Priority",
                "Flagged" if flagged else "Not Flagged"
            )

            st.progress(score)

            if flagged:
                st.warning(
                    "Prioritise this encounter for additional "
                    "follow-up review by healthcare professionals."
                )
            else:
                st.info(
                    "Not flagged for additional follow-up by "
                    "the model. Standard care must continue."
                )

            st.caption(
                "The model score is not a calibrated clinical "
                "probability. A non-flagged result does not "
                "establish that a patient is low risk."
            )

            with st.expander("View Processed Input Features"):
                st.dataframe(
                    input_df.T.rename(columns={0: "Value"})
                    .astype(str)
                )


# Model performance
with tab2:

    st.header("Independent Test Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "81.30%")
    col2.metric("Precision", "23.54%")
    col3.metric("Recall", "30.34%")

    col4, col5, col6 = st.columns(3)

    col4.metric("F1-score", "0.2651")
    col5.metric("ROC-AUC", "0.671")
    col6.metric("Flagged Encounters", "14.33%")

    st.subheader("Estimated Business Impact")

    col7, col8 = st.columns(2)

    col7.metric(
        "Cost Reduction vs Majority Baseline",
        "10.63%"
    )

    col8.metric(
        "Cost Reduction vs Default Threshold",
        "6.69%"
    )

    st.bar_chart(pd.DataFrame({
        "Estimated Cost": {
            "Majority Baseline": 8290,
            "Default Threshold": 7940,
            "Optimised Threshold": 7409
        }
    }))

    st.caption(
        "Estimated costs use hypothetical error-cost units "
        "with a false-negative to false-positive ratio of 5:1."
    )

    st.warning(
        "The model misses approximately 69.66% of actual "
        "early readmissions. It must not replace clinical assessment."
    )


# About the project
with tab3:

    st.header("About the Project")

    st.markdown("""
    ### Business Objective

    Support hospital discharge planning by prioritising
    encounters for additional post-discharge follow-up.

    ### Technical Approach

    - Data preprocessing and feature engineering
    - Comparative machine learning evaluation
    - XGBoost classification
    - Cost-sensitive threshold optimisation
    - Independent test evaluation

    ### Dataset

    Diabetes 130-US Hospitals for Years 1999–2008.

    Source: [UCI Machine Learning Repository](
    https://archive.ics.uci.edu/dataset/296)

    License: CC BY 4.0

    ### Limitations

    - Historical healthcare data
    - Moderate predictive performance
    - Limited recall
    - Uncalibrated model scores
    - Hypothetical business costs
    - No external clinical validation
    - Potential demographic disparities

    ### Academic Project

    M516 – Business Project in Big Data & AI

    GISMA University of Applied Sciences
    """)

st.divider()
st.caption(
    "Hospital Readmission Risk Assessment | "
    "Academic Machine Learning Prototype"
)
