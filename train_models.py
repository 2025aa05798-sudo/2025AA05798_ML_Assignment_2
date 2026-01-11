import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

# XGBoost
from xgboost import XGBClassifier

# Create model directory if not exists
os.makedirs("model", exist_ok=True)

# Load Dataset
data = pd.read_csv("data/heart.csv")

X = data.drop("target", axis=1)
y = data["target"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardization (important for Logistic Regression and KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, "model/scaler.pkl")

# Dictionary to store results
results = []

def evaluate_model(name, model, X_tr, X_te):
    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:,1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)

    results.append([name, acc, auc, prec, rec, f1, mcc])

    joblib.dump(model, f"model/{name}.pkl")
    print(f"{name} trained and saved successfully")

# 1. Logistic Regression
lr = LogisticRegression(max_iter=1000)
evaluate_model("Logistic_Regression", lr, X_train_scaled, X_test_scaled)

# 2. Decision Tree
dt = DecisionTreeClassifier(random_state=42)
evaluate_model("Decision_Tree", dt, X_train, X_test)

# 3. KNN
knn = KNeighborsClassifier(n_neighbors=5)
evaluate_model("KNN", knn, X_train_scaled, X_test_scaled)

# 4. Naive Bayes
nb = GaussianNB()
evaluate_model("Naive_Bayes", nb, X_train, X_test)

# 5. Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
evaluate_model("Random_Forest", rf, X_train, X_test)

# 6. XGBoost
# 6. XGBoost
xgb = XGBClassifier(eval_metric='logloss')
evaluate_model("XGBoost", xgb, X_train, X_test)


# Print Results Table
results_df = pd.DataFrame(results, columns=[
    "Model", "Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC"
])

print("\nModel Performance Comparison:\n")
print(results_df)

# Save results for README use
results_df.to_csv("model/model_results.csv", index=False)
print("\nAll results saved in model/model_results.csv")
