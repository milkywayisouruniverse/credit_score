import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Credit Risk / Loan Default Prediction")
st.write("Predict whether a loan applicant is **High Risk** or **Low Risk**.")

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("credit_data.csv")

target = "default"

# Encode categorical features
cat_cols = df.select_dtypes(include=["object"]).columns
encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop(columns=[target])
y = df[target]

# -----------------------------
# Train Model
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -----------------------------
# User Inputs
# -----------------------------
st.sidebar.header("📋 Applicant Details")

age = st.sidebar.slider("Age", 21, 65, 30)
income = st.sidebar.number_input("Annual Income", 20000, 150000, 50000)
employment_years = st.sidebar.slider("Employment Years", 0, 40, 5)
loan_amount = st.sidebar.number_input("Loan Amount", 1000, 50000, 10000)
interest_rate = st.sidebar.slider("Interest Rate (%)", 5.0, 30.0, 12.0)
credit_score = st.sidebar.slider("Credit Score", 300, 850, 650)
debt_to_income = st.sidebar.slider("Debt to Income Ratio", 0.1, 0.6, 0.3)
loan_term = st.sidebar.selectbox("Loan Term (Months)", [12, 24, 36, 60])
home_ownership = st.sidebar.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE"])
loan_purpose = st.sidebar.selectbox(
    "Loan Purpose",
    ["education", "car", "business", "personal", "home"]
)

# Encode user input
input_data = pd.DataFrame([{
    "age": age,
    "income": income,
    "employment_years": employment_years,
    "loan_amount": loan_amount,
    "interest_rate": interest_rate,
    "credit_score": credit_score,
    "debt_to_income": debt_to_income,
    "loan_term": loan_term,
    "home_ownership": encoders["home_ownership"].transform([home_ownership])[0],
    "loan_purpose": encoders["loan_purpose"].transform([loan_purpose])[0],
}])

input_scaled = scaler.transform(input_data)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Credit Risk"):
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("📊 Prediction Result")

    if probability > 0.5:
        st.error("❌ High Risk of Default")
    else:
        st.success("✅ Low Risk Applicant")

    st.write(f"**Default Probability:** `{probability:.2f}`")

    st.progress(min(int(probability * 100), 100))

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("Built with ❤️ using Machine Learning & Streamlit")
