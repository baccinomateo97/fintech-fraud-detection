import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"

TRAIN_CUTOFF = 284

RANDOM_STATE = 42

N_LEGITIMATE = 100000

features = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

target = "isFraud"


# ============================================================
# LOAD TRAIN DATA
# ============================================================

df = pd.read_csv(
    DATA_PATH,
    usecols=features + [target]
)

train_df = df[df["step"] <= TRAIN_CUTOFF]


# ============================================================
# SEPARATE CLASSES
# ============================================================

fraud_df = train_df[
    train_df["isFraud"] == 1
]

legitimate_df = train_df[
    train_df["isFraud"] == 0
]


# ============================================================
# UNDERSAMPLING
# ============================================================

legitimate_sample = legitimate_df.sample(
    n=N_LEGITIMATE,
    random_state=RANDOM_STATE
)

sampled_train = pd.concat(
    [fraud_df, legitimate_sample]
)

# Shuffle the sampled training rows
sampled_train = sampled_train.sample(
    frac=1,
    random_state=RANDOM_STATE
)


# ============================================================
# RESULTS
# ============================================================

print("\n--- RANDOM FOREST TRAIN SAMPLE ---")

print("Transactions:", len(sampled_train))

print("Frauds:", sampled_train["isFraud"].sum())

print(
    "Fraud rate:",
    sampled_train["isFraud"].mean() * 100
)

print(
    "Steps:",
    sampled_train["step"].min(),
    "-",
    sampled_train["step"].max()
)