# Fintech Fraud Detection

An end-to-end Machine Learning project exploring fraud detection
in financial transactions using Python, scikit-learn and the
PaySim synthetic dataset.

The project covers exploratory data analysis, feature engineering,
model training, evaluation, and an experimental risk decision engine.

The main objective is to explore how data analytics and Machine
Learning can be combined to identify suspicious transaction patterns
and support risk-based decisions.

## 1. Project Overview

Financial fraud detection is a challenging classification problem,
particularly because fraudulent transactions represent a very small
proportion of overall activity.

This project explores:

- Highly imbalanced classification.
- Temporal train/validation/test splitting.
- Feature selection and data leakage prevention.
- Logistic Regression and Random Forest.
- Undersampling strategies.
- Feature engineering.
- Model evaluation and interpretability.
- Risk-based decision policies.

The project is educational and uses synthetic data.
It is not intended for production fraud prevention.

## 2. Dataset

Dataset: PaySim Synthetic Financial Transactions.

| Metric | Value |
|---|---:|
| Total transactions | 6,362,620 |
| Legitimate transactions | 6,354,407 |
| Fraudulent transactions | 8,213 |
| Fraud prevalence | 0.129% |

The dataset contains simulated financial transactions,
including transaction types, amounts and account balances.

The target variable is `isFraud`:

- 0: Legitimate transaction
- 1: Fraudulent transaction

The dataset is not included in this repository.

## 3. Temporal Data Split

A temporal split was selected instead of a random split to
simulate training on historical transactions and evaluating
on subsequent activity.

| Dataset | Steps | Transactions | Frauds |
|---|---|---:|---:|
| Train | 1-284 | 3,921,810 | 3,235 |
| Validation | 285-355 | 1,192,074 | 728 |
| Test | 356-743 | 1,248,736 | 4,250 |

Train is used for model fitting.

Validation is used for comparing models and experimenting
with decision thresholds.

Test represents a later period used for additional
temporal evaluation.

An earlier exploratory experiment used steps 1-355 for
training and steps 356-743 for testing.

## 4. Feature Selection

The initial feature set included:

- step
- type
- amount
- oldbalanceOrg
- oldbalanceDest

Features were selected based on exploratory analysis
and their assumed availability at prediction time.

The following variables were excluded:

| Feature | Reason |
|---|---|
| newbalanceOrig | Potential post-transaction leakage |
| newbalanceDest | Potential post-transaction leakage |
| nameOrig | High-cardinality identifier |
| nameDest | High-cardinality identifier |
| isFlaggedFraud | Existing fraud-rule signal |
| isFraud | Prediction target |

The operational availability of destination account balances
would require additional verification in a real payment system.

## 5. Models

The project compares:

1. Dummy Baseline
2. Logistic Regression
3. Logistic Regression with balanced class weights
4. Random Forest V1
5. Random Forest V2
6. Random Forest V3

Random Forest models were trained using all available fraud
cases from Train and a random sample of 100,000 legitimate
transactions.

This reduced training costs while preserving all positive
examples.

Undersampling changes the training class distribution,
so model scores should not automatically be interpreted
as calibrated real-world fraud probabilities.

## 6. Feature Engineering

Random Forest V3 introduces two additional features.

### origin_balance_zero

Indicates whether the origin account balance is zero.

### amount_to_origin_balance

Measures the transaction amount relative to the origin
account balance.

For positive balances:

amount_to_origin_balance = amount / oldbalanceOrg

For zero balances, the ratio is assigned a conventional
value of zero and a separate indicator identifies the case.

Feature engineering is centralized in:

`src/features.py`

## 7. Validation Results

Average Precision was selected as a primary ranking metric
because fraud is extremely rare in the dataset.

| Model | Average Precision |
|---|---:|
| Logistic Regression Balanced V2 | 0.1061 |
| Random Forest V1 | 0.6648 |
| Random Forest V2 | 0.7119 |
| Random Forest V3 | 0.9999 |

Random Forest V3 achieved:

- Precision: 97.98%
- Recall: 100%
- False Positives: 15
- False Negatives: 0

These classification metrics use a threshold of 0.50.

The results are specific to the PaySim validation period.

## 8. Key Findings

Feature engineering produced a substantial improvement
in model performance.

Further investigation revealed a strong relationship
between transaction amounts and origin account balances.

Among fraudulent transactions with positive origin balances,
approximately 98.12% transferred an amount close to the
entire available balance.

Only approximately 0.23% of legitimate transactions with
positive origin balances exhibited the same behavior.

Additional analysis found that 145 of the 154 fraudulent
transactions outside this pattern had an amount of
exactly 10 million.

These findings suggest that the synthetic dataset contains
highly structured fraud patterns.

The exceptionally high performance of Random Forest V3
may therefore depend on characteristics of the simulation
that would not necessarily generalize to real financial
transactions.

## 9. Additional Temporal Evaluation

Random Forest V2 and V3 were also evaluated on transactions
from steps 356-743.

| Metric | Random Forest V2 | Random Forest V3 |
|---|---:|---:|
| Average Precision | 0.8162 | 0.9995 |
| Precision | 74.74% | 99.55% |
| Recall | 74.82% | 99.67% |
| False Positives | 1,075 | 19 |
| False Negatives | 1,070 | 14 |

Classification metrics use a threshold of 0.50.

These results demonstrate strong temporal performance
within PaySim.

However, the test period was also examined during earlier
exploratory work, so this should not be considered a fully
blind final evaluation.

## 10. Experimental Risk Engine

The project includes a simple decision engine that converts
model scores into simulated actions.

| Fraud Score | Risk Level | Decision |
|---|---|---|
| Below 0.50 | LOW | APPROVE |
| 0.50 to below 0.90 | MEDIUM | REVIEW |
| 0.90 or higher | HIGH | BLOCK |

These thresholds are illustrative and were explored using
Validation data.

They are not economically optimized or validated for
real payment decisions.

The decision logic is implemented in:

`src/risk_engine.py`

## 11. Project Structure

```text
fintech-fraud-detection/
|
|-- data/
|   |-- raw/
|
|-- models/
|
|-- src/
|   |-- config.py
|   |-- features.py
|   |-- train_rf.py
|   |-- train.py
|   |-- evaluate.py
|   |-- evaluate_temporal.py
|   |-- inference.py
|   |-- risk_engine.py
|
|-- experiments/
|   |-- eda/
|   |-- training/
|   |-- evaluation/
|
|-- tests/
|   |-- test_features.py
|
|-- requirements.txt
|-- README.md
|-- .gitignore
```

Historical experiments are preserved separately from the
main application components.

## 12. Running the Project

Create and activate a Python virtual environment.

Install dependencies:

```bash
pip install -r requirements.txt
```

Run feature engineering tests:

```bash
python -m tests.test_features
```

Check available Random Forest training options:

```bash
python src/train_rf.py --help
```

Run an inference example:

```bash
python -m src.inference
```

The inference script loads a previously trained model
and returns:

- Fraud score
- Risk level
- Simulated decision

The PaySim dataset and trained model files are excluded
from Git.

To reproduce training, the dataset must be placed at
the path configured in `src/config.py`.

Inference requires a locally available trained model.

### AI explanations for analysts

The `ai_explanations/` module adds a structured explanation to the
experimental risk assessment.

The workflow is:

1. Validate the example transaction.
2. Calculate its score using Random Forest V3.
3. Apply the existing risk decision policy.
4. Prepare transaction details and calculations in Python.
5. Request and validate a structured explanation from OpenAI.

The explanation contains an operation summary, the engine assessment,
an observation and a limitation.

#### Setup

Install the dependencies from `requirements.txt`.

Place the trained model at:

```text
models/random_forest_v3.joblib
```

Create a `.env` file in the repository root:

```dotenv
OPENAI_API_KEY=your_api_key_here
```

The `.env` file and model artifacts are excluded from Git.
Never commit an actual API key.

#### Run the complete example

From the repository root, with the virtual environment activated:

```bash
python -m ai_explanations.run_assessment
```

This command evaluates an example transaction with the local model,
prints its data and assessment, and requests an explanation from OpenAI.
The API request consumes credits billed separately from ChatGPT.

Handled API errors, incomplete responses and output validation failures
leave the original assessment visible and report that the explanation
is unavailable.

#### Tests

Run the context validation and simulated API failure tests:

```bash
python -m unittest discover -s tests -p "test_prepare_context.py" -v
python -m unittest discover -s tests -p "test_explain_risk.py" -v
```

Run the integration test:

```bash
python -m unittest discover -s tests -p "test_run_assessment.py" -v
```

The integration test requires the local V3 model. It checks the reference
example and replaces the explanation function with a simulated response.
None of these tests makes a real OpenAI API request.

#### Explanation limitations

The model score and decision are calculated independently of the LLM.
The LLM is instructed not to change them, confirm fraud, or invent causes.

Structured output validation checks the response format, not the factual
accuracy of every sentence. Generated explanations still require review.

The amount-to-balance percentage is a descriptive calculation, not
evidence of which features caused the model score. Scores are not
calibrated real-world fraud probabilities.

This workflow uses synthetic PaySim data and is intended for educational
purposes, not real payment decisions.

## 13. Reproducibility

Random Forest V3 was independently retrained using the
unified training script, the same temporal training period,
undersampling strategy, feature engineering and hyperparameters.

The reproduced model achieved the same validation metrics
as the original model:

| Metric | Original V3 | Reproduced V3 |
|---|---:|---:|
| Average Precision | 0.999948 | 0.999948 |
| Precision | 0.979812 | 0.979812 |
| Recall | 1.000000 | 1.000000 |
| False Positives | 15 | 15 |
| False Negatives | 0 | 0 |

The maximum absolute difference between predicted scores
was approximately 3.33e-16, consistent with floating-point
numerical precision.

The experiment can be reproduced with:

```bash
python src/train_rf.py --version v3 --output models/rf_v3_reproduced.joblib
```
The original model artifact is not overwritten.

## 14. Limitations

- PaySim contains synthetic rather than real financial transactions.
- Fraud patterns may reflect the dataset generation process.
- Model scores have not been calibrated as real fraud probabilities.
- Random Forest was trained using undersampling.
- Operational costs and fraud losses were not modeled.
- The temporal test set was not completely isolated from exploration.
- The system has not been validated for production deployment.

## 15. Next Steps

- Improve automated testing.
- Consolidate evaluation scripts.
- Add input validation.
- Develop an interactive application.
- Improve model reproducibility and artifact management.
- Explore probability calibration.
- Evaluate the system on additional datasets.

## 13. Disclaimer

This project is intended for educational and experimental
purposes only.

It should not be used to approve, reject, or block real
financial transactions.