
# Application Testing Report

## 1. Testing Objective

The objective is to verify the functionality, reliability and
prediction consistency of the Streamlit-based hospital readmission
risk assessment application.

## 2. Testing Methodology

Functional testing was conducted using two hypothetical hospital
encounters with different patient and clinical characteristics.

The tests evaluated input handling, automatic feature engineering,
model prediction, threshold classification and consistency between
the analytical notebook and the deployed prototype.

## 3. Functional Test Results

| Test ID | Test Description | Status |
|---|---|---|
| T01 | Application launch | Passed |
| T02 | Saved model loading | Passed |
| T03 | Configuration loading | Passed |
| T04 | Manual input submission | Passed |
| T05 | Automatic feature engineering | Passed |
| T06 | Risk score generation | Passed |
| T07 | Flagged classification | Passed |
| T08 | Non-flagged classification | Passed |
| T09 | Notebook prediction consistency | Passed |
| T10 | Automatic sample loading | Passed |

## 4. Prediction Consistency

| Test Case | Notebook Score | App Score | Classification |
|---|---:|---:|---|
| Sample 1 | 0.816 | 0.816 | Flagged |
| Sample 2 | 0.256 | 0.256 | Not Flagged |

Both predictions matched to three decimal places.

## 5. Feature Engineering Verification

| Engineered Feature | Sample 1 | Sample 2 |
|---|---:|---:|
| Total previous visits | 10 | 0 |
| Previous inpatient flag | 1 | 0 |
| Previous emergency flag | 1 | 0 |
| Active medications | 2 | 1 |
| Medication changes | 1 | 0 |

All engineered features matched the expected values.

## 6. Decision Threshold Verification

The application correctly applied the optimised threshold of 0.61.

- Sample 1: 0.816 >= 0.61 — Flagged.
- Sample 2: 0.256 < 0.61 — Not Flagged.

## 7. Testing Limitations

Testing was limited to two hypothetical encounters and the
existing development environment.

Comprehensive edge-case testing, fresh-environment testing,
security testing, load testing and external clinical validation
remain outside the scope of the completed functional tests.

## 8. Conclusion

All documented functional tests passed successfully.
The application reproduced the notebook predictions and correctly
implemented the cost-sensitive decision threshold.

The results demonstrate software functionality and prediction
consistency, but do not establish clinical effectiveness or safety.
