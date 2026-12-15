## Feature Selection

### Baseline V1

| Feature | Included | Rationale |
|---------|----------|-----------|
| step | Yes | Temporal information available at transaction time |
| type | Yes | Fraud concentration differs strongly by transaction type |
| amount | Yes | Fraudulent transactions show higher transaction amounts |
| oldbalanceOrg | Yes | Pre-transaction origin balance |
| oldbalanceDest | Yes | Pre-transaction destination balance |
| newbalanceOrig | No | Potential post-transaction leakage |
| newbalanceDest | No | Potential post-transaction leakage |
| nameOrig | No | High-cardinality account identifier |
| nameDest | No | High-cardinality account identifier |
| isFlaggedFraud | No | Existing fraud-rule signal / potential leakage |
| isFraud | Target | Prediction target |

## Train/Test Strategy

A temporal split was used instead of a random split.

Train:
steps 1-355
5,113,884 transactions
3,963 fraud cases
fraud rate: 0.0775%

Test:
steps 356-743
1,248,736 transactions
4,250 fraud cases
fraud rate: 0.3403%

The temporal split was selected to simulate a production scenario in which the model is trained on historical transactions and evaluated on future transactions.

### Dummy Baseline

A naive baseline that predicts every transaction as legitimate was evaluated.

Results:

- Accuracy: 99.66%
- Precision: 0.00%
- Recall: 0.00%

Despite its very high accuracy, the baseline detects none of the
fraudulent transactions. This demonstrates why accuracy alone is
not an appropriate evaluation metric for this highly imbalanced
fraud detection problem.