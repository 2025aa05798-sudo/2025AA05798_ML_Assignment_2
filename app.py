import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, matthews_corrcoef
import seaborn as sns
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(page_title="Heart Disease Prediction App", layout="wide")

st.title("Heart Disease Prediction - Machine Learning Models")

st.markdown("### 📥 Download Sample Test CSV")
st.markdown(
    "[Click here to download test_data.csv](https://raw.githubusercontent.com/2025aa05798-sudo/2025AA05798_ML_Assignment_2/main/data/test_data.csv)"
)

st.write("Upload a test dataset, select a trained model, and view its performance metrics.")


# Load models
models = {
    "Logistic Regression": joblib.load("model/Logistic_Regression.pkl"),
    "Decision Tree": joblib.load("model/Decision_Tree.pkl"),
    "KNN": joblib.load("model/KNN.pkl"),
    "Naive Bayes": joblib.load("model/Naive_Bayes.pkl"),
    "Random Forest": joblib.load("model/Random_Forest.pkl"),
    "XGBoost": joblib.load("model/XGBoost.pkl")
}

scaler = joblib.load("model/scaler.pkl")

# File upload
uploaded_file = st.file_uploader("Upload your test CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset Preview")
    st.write(data.head())

    if "target" not in data.columns:
        st.error("Uploaded dataset must contain a 'target' column.")
    else:
        X = data.drop("target", axis=1)
        y = data["target"]

        # Model selection
        model_name = st.selectbox("Select a Model", list(models.keys()))
        model = models[model_name]

        # Scaling for required models
        if model_name in ["Logistic Regression", "KNN"]:
            X_scaled = scaler.transform(X)
            X_input = X_scaled
        else:
            X_input = X

        # Prediction
        y_pred = model.predict(X_input)
        y_prob = model.predict_proba(X_input)[:, 1]

        # Metrics
        acc = accuracy_score(y, y_pred)
        auc = roc_auc_score(y, y_prob)
        prec = precision_score(y, y_pred)
        rec = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        mcc = matthews_corrcoef(y, y_pred)

        st.subheader("Model Performance Metrics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{acc:.4f}")
        col1.metric("AUC", f"{auc:.4f}")
        col2.metric("Precision", f"{prec:.4f}")
        col2.metric("Recall", f"{rec:.4f}")
        col3.metric("F1 Score", f"{f1:.4f}")
        col3.metric("MCC", f"{mcc:.4f}")

        # Confusion Matrix
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y, y_pred)

        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

