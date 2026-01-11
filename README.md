# Heart Disease Prediction using Machine Learning

## Problem Statement
The objective of this project is to build and compare multiple machine learning classification models to predict the presence of heart disease in patients based on medical attributes. The project demonstrates an end-to-end machine learning pipeline including data preprocessing, model training, evaluation using standard metrics, and deployment through an interactive Streamlit web application.

## Dataset Description
The dataset used is the Heart Disease UCI dataset, obtained from a public repository. It consists of 1025 records and 14 columns, where 13 columns are input features and 1 column is the target variable.

Target Variable:
- `target`:  
  - 1 → Presence of heart disease  
  - 0 → No heart disease  

Features include:
- age: Age of the patient  
- sex: Gender (1 = male, 0 = female)  
- cp: Chest pain type  
- trestbps: Resting blood pressure  
- chol: Serum cholesterol  
- fbs: Fasting blood sugar  
- restecg: Resting electrocardiographic results  
- thalach: Maximum heart rate achieved  
- exang: Exercise-induced angina  
- oldpeak: ST depression induced by exercise  
- slope: Slope of the peak exercise ST segment  
- ca: Number of major vessels colored by fluoroscopy  
- thal: Thalassemia status  

The dataset satisfies the assignment requirements with more than 12 features and more than 500 instances.

## Models Used and Performance Comparison

The following machine learning models were implemented and evaluated on the same dataset:

1. Logistic Regression  
2. Decision Tree Classifier  
3. K-Nearest Neighbors (KNN)  
4. Naive Bayes  
5. Random Forest (Ensemble)  
6. XGBoost (Ensemble)

The performance of each model was evaluated using the following metrics:
- Accuracy  
- AUC Score  
- Precision  
- Recall  
- F1 Score  
- Matthews Correlation Coefficient (MCC)

### Model Performance Comparison Table

| Model               | Accuracy | AUC     | Precision | Recall  | F1 Score | MCC     |
|--------------------|----------|---------|-----------|---------|----------|---------|
| Logistic Regression| 0.8098   | 0.9298  | 0.7619    | 0.9143  | 0.8312   | 0.6309  |
| Decision Tree      | 0.9854   | 0.9857  | 1.0000    | 0.9714  | 0.9855   | 0.9712  |
| KNN                | 0.8634   | 0.9630  | 0.8738    | 0.8571  | 0.8654   | 0.7269  |
| Naive Bayes        | 0.8293   | 0.9043  | 0.8070    | 0.8762  | 0.8402   | 0.6602  |
| Random Forest      | 1.0000   | 1.0000  | 1.0000    | 1.0000  | 1.0000   | 1.0000  |
| XGBoost            | 1.0000   | 1.0000  | 1.0000    | 1.0000  | 1.0000   | 1.0000  |

## Model Performance Observations

| ML Model           | Observation about model performance |
|-------------------|-------------------------------------|
| Logistic Regression | Performed reasonably well with good AUC and recall, indicating strong capability in identifying heart disease cases. However, its overall accuracy and MCC are lower compared to tree-based and ensemble models. |
| Decision Tree      | Achieved very high accuracy and MCC, showing that it can capture complex patterns in the data effectively. However, it may be prone to overfitting on small variations in the dataset. |
| KNN                | Provided balanced performance with good AUC and F1 score. Its results depend strongly on feature scaling and the choice of K value. |
| Naive Bayes        | Showed decent performance with fast computation. It performs well despite its strong independence assumptions, but slightly lags behind other models in overall accuracy. |
| Random Forest      | Achieved perfect performance across all metrics, indicating excellent generalization and robustness by combining multiple decision trees. It is the best performing model in this experiment. |
| XGBoost            | Also achieved perfect scores across all metrics, demonstrating its powerful boosting mechanism and ability to handle complex patterns efficiently. It matches Random Forest as the top-performing model. |
