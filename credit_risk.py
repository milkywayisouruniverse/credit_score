import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTE
import shap

# -----------------------------
# 1. Load Dataset
# -----------------------------
# Replace with your dataset path
df = pd.read_csv("credit_data.csv")

print(df.head())
print(df.info())

# -----------------------------
# 2. Target Variable
# -----------------------------
# Assume:
# 1 = Default
# 0 = No Default
target = "default"

# -----------------------------
# 3. Handle Missing Values
# -----------------------------
df.fillna(df.median(numeric_only=True), inplace=True)

# -----------------------------
# 4. Encode Categorical Features
# -----------------------------
cat_cols = df.select_dtypes(include=["object"]).columns

le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# -----------------------------
# 5. Split Data
# -----------------------------
X = df.drop(columns=[target])
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# 6. Scaling
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 7. Handle Imbalance (SMOTE)
# -----------------------------
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

# -----------------------------
# 8. Models
# -----------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200),
    "XGBoost": XGBClassifier(
        eval_metric="logloss",
        use_label_encoder=False
    )
}

# -----------------------------
# 9. Train & Evaluate
# -----------------------------
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print(f"\n{name}")
    print(classification_report(y_test, preds))
    print("ROC AUC:", roc_auc_score(y_test, probs))

# -----------------------------
# 10. Explainability (SHAP)
# -----------------------------
best_model = models["XGBoost"]

explainer = shap.Explainer(best_model)
shap_values = explainer(X_test[:200])

shap.plots.beeswarm(shap_values)
