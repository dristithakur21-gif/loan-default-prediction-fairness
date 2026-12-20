# Loan Default Prediction with Fairness Audit

## Project Overview

This project develops a machine learning model to predict loan default risk using applicant financial and demographic information.

The project focuses on three key aspects:

- **Predictive modelling:** Identifying applicants who may be at risk of default.
- **Fairness evaluation:** Examining differences in model predictions across gender groups.
- **Model explainability:** Using SHAP (SHapley Additive exPlanations) to understand the features influencing predictions.

The objective is to explore the relationship between predictive performance, model interpretability, and fairness in credit risk assessment.
## Dataset

**Source:** [Home Credit Default Risk – Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data)

The project uses the `application_train.csv` dataset, containing information about loan applicants and their repayment outcomes.

- **Observations:** 307,511
- **Features:** 122 original columns, including the target variable
- **Target variable:** `TARGET`
  - `0`: Loan repaid
  - `1`: Loan defaulted

### Class Distribution

The dataset is imbalanced:

- Non-default cases: 91.93%
- Default cases: 8.07%

This class imbalance was considered during model development.
## Methodology

### 1. Exploratory Data Analysis (EDA)

- Examined dataset dimensions, data types and missing values.
- Analysed class imbalance and duplicate records.
- Studied relationships between applicant characteristics and loan default.
- Investigated numerical and categorical features.

### 2. Data Preprocessing

- Median imputation for numerical features.
- Most-frequent imputation for categorical features.
- Standard scaling of numerical variables.
- One-hot encoding of categorical variables.
- Stratified train-validation-test split:
  - Training: 60%
  - Validation: 20%
  - Testing: 20%

### 3. Model Development

Three classification algorithms were explored:

- Logistic Regression
- Random Forest
- XGBoost

Class imbalance was addressed using class weights and `scale_pos_weight` for XGBoost.

XGBoost was selected as the final model based on its validation performance.
## Model Performance

The final XGBoost model was evaluated on an untouched test set.

| Metric | Score |
|---|---:|
| ROC-AUC | 0.7581 |
| PR-AUC | 0.2469 |
| Precision | 0.2415 |
| Recall | 0.4173 |
| F1-score | 0.3059 |

### Interpretation

- ROC-AUC indicates moderate ability to distinguish between default and non-default applicants.
- PR-AUC is particularly relevant because the dataset has an imbalanced target.
- The model identifies approximately 41.73% of actual defaulters at the selected classification threshold.
- Precision of 24.15% indicates that many applicants flagged as potential defaulters do not actually default.

The classification threshold was selected using validation data to maximise the F1-score. The final test set was kept separate for evaluation.
## Fairness Audit

The final model was evaluated across female and male applicant groups using gender as the sensitive feature.

### Group-wise Results

| Metric | Female | Male |
|---|---:|---:|
| Actual default rate | 6.99% | 10.17% |
| Predicted default rate | 10.66% | 20.32% |
| Recall | 34.94% | 50.78% |
| False Positive Rate | 8.84% | 16.87% |
| Precision | 22.91% | 25.41% |

### Fairness Metrics

| Metric | Difference |
|---|---:|
| Demographic Parity Difference | 0.0966 |
| Equalized Odds Difference | 0.1583 |

### Findings

- Male applicants were flagged as potential defaulters more frequently than female applicants.
- The model had higher recall for male applicants.
- The false positive rate was also higher for male applicants.
- The results indicate disparities in predictive outcomes across gender groups.

These findings identify potential fairness concerns but do not establish causal or intentional discrimination. The audit is limited to the two gender groups with sufficient observations.