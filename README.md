
# Hospital Readmission Risk Prediction

## Project Overview

This project develops a cost-sensitive machine learning solution
to predict hospital readmissions within 30 days among diabetic
patients and support post-discharge follow-up prioritisation.

**Module:** M516 – Business Project in Big Data & AI

**University:** GISMA University of Applied Sciences

## Business Problem

Early hospital readmissions create operational and financial
challenges for healthcare organisations. This project investigates
how machine learning can support targeted follow-up and efficient
resource allocation.

## Dataset

- Dataset: Diabetes 130-US Hospitals for Years 1999–2008
- Source: UCI Machine Learning Repository
- Original records: 101,766 hospital encounters
- Target: Readmission within 30 days
- License: CC BY 4.0
- URL: https://archive.ics.uci.edu/dataset/296
- DOI: https://doi.org/10.24432/C5230J

## Methodology

1. Data understanding and exploratory data analysis
2. Data cleaning and feature engineering
3. Data splitting and preprocessing
4. Comparative machine learning evaluation
5. Cost-sensitive threshold optimisation
6. Independent test evaluation
7. Feature importance and interpretation
8. Model persistence and application development
9. Functional testing

## Models Evaluated

- Dummy Classifier
- Logistic Regression
- Random Forest
- XGBoost

XGBoost was selected based on cost-sensitive validation
performance, using an optimised decision threshold of 0.61.

## Final Model Performance

| Metric | Test Result |
|---|---:|
| Accuracy | 81.30% |
| Precision | 23.54% |
| Recall | 30.34% |
| F1-score | 0.2651 |
| ROC-AUC | 0.671 |
| Average Precision | 0.2204 |

## Business Impact

| Business Metric | Result |
|---|---:|
| Majority baseline cost | 8290 |
| Default threshold cost | 7940 |
| Optimised threshold cost | 7409 |
| Cost reduction vs majority baseline | 10.63% |
| Cost reduction vs default threshold | 6.69% |
| Encounters prioritised for follow-up | 14.33% |

The estimated costs use a hypothetical false-negative to
false-positive cost ratio of 5:1. These results do not represent
verified financial savings.

## Streamlit Application

The interactive application provides:

- Patient encounter input forms
- Automatic feature engineering
- Readmission risk scoring
- Cost-sensitive follow-up prioritisation
- Automatic loading of demonstration encounters
- Model performance and business impact visualisation
- Ethical considerations and clinical disclaimers

## Functional Testing

| Test Case | Notebook Score | App Score | Classification |
|---|---:|---:|---|
| Sample 1 | 0.816 | 0.816 | Flagged |
| Sample 2 | 0.256 | 0.256 | Not Flagged |

Both hypothetical encounters passed feature engineering,
prediction consistency and automatic sample loading tests.

## Installation

Install the required Python dependencies:

    pip install -r requirements.txt

## Running the Application

From the main project directory, execute:

    python -m streamlit run app.py

Open the application in a web browser:

http://localhost:8501

## Project Files

    diabetes-readmission-prediction/
    |
    |-- data/
    |   |-- raw/
    |   |   |-- diabetic_data.csv
    |   |   |-- IDS_mapping.csv
    |   |-- processed/
    |       |-- diabetic_data_cleaned.csv
    |       |-- diabetic_data_engineered.csv
    |       |-- patient_groups.csv
    |-- docs/
    |   |-- testing_report.md
    |-- models/
    |   |-- readmission_model.joblib
    |   |-- model_config.json
    |   |-- input_schema.json
    |   |-- sample_cases.json
    |-- 01_diabetes_readmission_analysis.ipynb
    |-- app.py
    |-- requirements.txt
    |-- README.md

The analytical Jupyter notebook contains the complete
data analysis, modelling and business evaluation workflow.

## Limitations

- Historical healthcare data from 1999–2008
- Moderate predictive performance
- Limited recall
- Uncalibrated model scores
- Hypothetical business error costs
- Potential demographic disparities
- No external clinical validation

## Ethical Disclaimer

This application is an academic decision support prototype.
It is not validated for clinical use and must not replace
professional medical judgement.

The model score is not a calibrated clinical probability.
A non-flagged prediction does not establish that a patient
is low risk.

## Conclusion

The project demonstrates how cost-sensitive machine learning
can support healthcare resource prioritisation while recognising
the importance of patient safety, human oversight and
responsible AI implementation.
