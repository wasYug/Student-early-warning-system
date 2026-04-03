import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.feature_engineering import FeatureEngineer

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_csv("data/data.csv")   # <-- change path

# -----------------------------
# 2. Define features & target
# -----------------------------
X = df.drop("risk", axis=1)   # <-- replace "target"
y = df["risk"]

mapping = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

y = df["risk"].map(mapping)

# -----------------------------
# 3. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Pipeline
# -----------------------------
pipeline = Pipeline([
    ("feature_engineering", FeatureEngineer()),
    ("model", XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        subsample=0.9,
        reg_lambda=1,
        reg_alpha=1,
        n_estimators=200,
        min_child_weight=3,
        max_depth=4,
        learning_rate=0.1,
        gamma=0,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42
    ))
])

# -----------------------------
# 5. Train
# -----------------------------
pipeline.fit(X_train, y_train)

# -----------------------------
# 6. Save model

FEATURE_ORDER = X.columns.tolist()
# -----------------------------
os.makedirs("model", exist_ok=True)
joblib.dump({
    "model": pipeline,
    "features": FEATURE_ORDER
}, "model/pipeline.pkl")

print("✅ Model trained and saved") 