# UPI Fraud Detection System

This project implements a UPI (Unified Payments Interface) fraud detection system using machine learning. It includes data preprocessing, feature selection, handling class imbalance with SMOTE, multiple ML models, hyperparameter tuning, and visualization of model performance with confusion matrices and Precision-Recall curves.

---

## **Features**

- ✅ Data Cleaning (Boolean & Timestamp handling)  
- ✅ Categorical Encoding (Label Encoding)  
- ✅ Feature Scaling (Standard Scaler)  
- ✅ Class Imbalance Handling (SMOTE)  
- ✅ Feature Selection (Top 10 features using Random Forest)  
- ✅ Model Tuning (GridSearchCV for XGBoost & Random Forest)  
- ✅ Model Comparison: Logistic Regression, SVM, Decision Tree, Random Forest, Gradient Boosting, XGBoost  
- ✅ Confusion Matrix visualization for all models  
- ✅ Precision-Recall Curves for model comparison  

---

## **Dataset**

- The dataset used is `synthetic_indian_upi_fraud_data.csv`.  
- Make sure the dataset is in the same directory as the script or update the path in the code.  
- The dataset includes transaction features and a `FraudFlag` target column.

---


1. Clone the repository:

```bash
git clone https://github.com/your-username/upi-fraud-detection.git
cd upi-fraud-detection