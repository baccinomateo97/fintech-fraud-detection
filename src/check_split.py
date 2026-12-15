import pandas as pd

# ============================================================
# DATASET
# ============================================================

DATA_PATH = "data/raw/PS_20174392719_1491204439457_log.csv"

# Load only the columns needed for this analysis
df = pd.read_csv(
    DATA_PATH,
    usecols=["step", "isFraud"]
)


# ============================================================
# TEMPORAL SPLIT
# ============================================================

train_cutoff = 284
validation_cutoff = 355

# Train: historical transactions
train_df = df[df["step"] <= train_cutoff]

# Validation: used for model tuning and threshold selection
validation_df = df[
    (df["step"] > train_cutoff)
    & (df["step"] <= validation_cutoff)
]

# Test: future transactions
test_df = df[df["step"] > validation_cutoff]


# ============================================================
# SPLIT ANALYSIS
# ============================================================

def show_split_info(name, data):

    print(f"\n--- {name} ---")

    print("Transactions:", len(data))

    print("Frauds:", data["isFraud"].sum())

    print("Fraud rate:", data["isFraud"].mean() * 100)

    print(
        "Steps:",
        data["step"].min(),
        "-",
        data["step"].max()
    )


show_split_info("TRAIN", train_df)
show_split_info("VALIDATION", validation_df)
show_split_info("TEST", test_df)