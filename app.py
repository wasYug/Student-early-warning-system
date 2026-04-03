import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Load Model (cached)
# -----------------------------
@st.cache_resource
def load_model():
    loaded = joblib.load("model/pipeline.pkl")
    return loaded["model"], loaded["features"]

model, FEATURE_ORDER = load_model()

# -----------------------------
# Title
# -----------------------------
st.title("🎓 Student Performance Classifier")

st.write("Predict student category using ML pipeline")

# -----------------------------
# Sidebar (Navigation)
# -----------------------------
menu = st.sidebar.selectbox("Menu", ["Predict", "Model Info", "Batch Test"])

# -----------------------------
# 1. Predict Section
# -----------------------------
if menu == "Predict":import numpy as np

label_map = {
    0: "Low",
    1: "Medium",
    2: "High"
}

if menu == "Predict":
    
    st.header("🔍 Test Single Input")

    assignment = st.number_input("Assignment Score", 0, 100)
    quiz = st.number_input("Quiz Score", 0, 100)
    attendance = st.number_input("Attendance", 0.0, 100.0)
    study_time = st.number_input("Study Time", 0.0, 100.0)
    failures = st.number_input("Failures", 0, 10)

    if st.button("Predict"):

        # -----------------------------
        # Create input dataframe
        # -----------------------------
        data = pd.DataFrame([{
        "attendance": attendance,
        "assignment": assignment,
        "quiz": quiz,
        "study_time": study_time,
        "failures": failures
        }])
        data = data[FEATURE_ORDER]
        # -----------------------------
        # Model prediction
        # -----------------------------
        probs = model.predict_proba(data)[0]

        # Adjust probabilities (your logic)
        adjusted_probs = probs * np.array([1, 1, 1.2])
        pred_class = np.argmax(adjusted_probs)

        # -----------------------------
        # Output Section
        # -----------------------------
        st.subheader("📊 Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Low", f"{probs[0]:.2f}")
        col2.metric("Medium", f"{probs[1]:.2f}")
        col3.metric("High", f"{probs[2]:.2f}")

        st.subheader("🎯 Final Prediction")
        st.success(label_map[pred_class])

        # -----------------------------
        # Optional Chart
        # -----------------------------
        prob_df = pd.DataFrame({
            "Class": ["Low", "Medium", "High"],
            "Probability": probs
        })

        st.bar_chart(prob_df.set_index("Class"))

# -----------------------------
# 2. Model Info Section
# -----------------------------
elif menu == "Model Info":

    st.header("📊 Model Details")

    st.write("Model: XGBoost Classifier")
    st.write("Classes: 3")

    st.subheader("Hyperparameters")
    st.json(model.named_steps["model"].get_params())

# -----------------------------
# 3. Batch Testing Section
# -----------------------------
elif menu == "Batch Test":

    st.header("📂 Upload CSV for Batch Prediction")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file:
        df = pd.read_csv(file)

        st.write("Preview:")
        st.dataframe(df.head())

        if st.button("Run Predictions"):
            preds = model.predict(df)

            df["prediction"] = preds

            st.success("Done ✅")
            st.dataframe(df)

            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download Results", csv, "predictions.csv")