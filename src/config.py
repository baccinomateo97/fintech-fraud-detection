# ============================================================
# PROJECT CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"

TRAIN_CUTOFF = 284
VALIDATION_CUTOFF = 355

RANDOM_STATE = 42

N_LEGITIMATE = 100000

TARGET = "isFraud"

# ============================================================
# FEATURE SETS
# ============================================================

FEATURES_V1 = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

FEATURES_V2 = [
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

FEATURES_V3 = [
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "origin_balance_zero",
    "amount_to_origin_balance"
]

# ============================================================
# RANDOM FOREST CONFIGURATION
# ============================================================

RF_CONFIG = {
    "n_estimators": 100,
    "max_depth": 12,
    "min_samples_leaf": 10,
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}