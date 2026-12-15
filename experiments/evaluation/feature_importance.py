import pandas as pd
import joblib

# ============================================================
# LOAD MODEL
# ============================================================

MODEL_PATH = "models/random_forest_v1.joblib"

model = joblib.load(MODEL_PATH)

# ============================================================
# ACCESS PIPELINE COMPONENTS
# ============================================================

preprocessor = model.named_steps["preprocessor"]

classifier = model.named_steps["classifier"]

# ============================================================
# FEATURE NAMES
# ============================================================

feature_names = preprocessor.get_feature_names_out()

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importances = classifier.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\n--- RANDOM FOREST FEATURE IMPORTANCE ---")

print(importance_df.to_string(index=False))