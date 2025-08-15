import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV # GridSearchCV added
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, precision_recall_curve

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from collections import Counter
import warnings

# Suppress warnings for cleaner output, especially from use_label_encoder
warnings.filterwarnings("ignore", category=UserWarning)

# 1. Load data
df = pd.read_csv('synthetic_indian_upi_fraud_data.csv')

# 2. Clean column names and convert boolean
df.columns = df.columns.str.strip()
# Robust conversion for boolean-like strings and then to 1/0
for col in df.select_dtypes(include='object').columns:
    if df[col].astype(str).str.lower().isin(['true', 'false']).any():
        df[col] = df[col].astype(str).str.lower().map({'true': True, 'false': False, '1': True, '0': False, None: False})
df = df.applymap(lambda x: 1 if x is True else (0 if x is False else x))

# 3. Timestamp handling
if 'Timestamp' in df.columns:
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Hour'] = df['Timestamp'].dt.hour
    df['Day'] = df['Timestamp'].dt.day
    df['Month'] = df['Timestamp'].dt.month
    df.drop(columns=['Timestamp'], inplace=True)

# 4. Encode categoricals
for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# 5. Separate features and target
X = df.drop(columns=['FraudFlag'])
y = df['FraudFlag']

# --- 6. Feature Selection using RandomForest ---
print("Performing Feature Selection using RandomForest...")
rf_feature_selector = RandomForestClassifier(random_state=42)
rf_feature_selector.fit(X, y)
importances = pd.Series(rf_feature_selector.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)
X = X[top_features.index] # Update X to only include top features

print("✅ Selected Top 10 Features:", list(X.columns))

# 7. SMOTE for class balance
print("\nHandling Class Imbalance with SMOTE...")
print("Before SMOTE:", Counter(y))
X_res, y_res = SMOTE(random_state=42).fit_resample(X, y)
print("After SMOTE:", Counter(y_res))

# 8. Train-test split
print("\nSplitting Data into Training and Test Sets...")
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# 9. Scale features
print("Scaling Features...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 10. Define models and their hyperparameter grids for tuning
models_to_tune = {
    "XGBoost": {
        "model": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
        "param_grid": {
            'learning_rate': [0.01, 0.1],
            'max_depth': [3, 5],
            'n_estimators': [100, 150],
            'subsample': [0.8, 1.0]
        }
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "param_grid": {
            'n_estimators': [100, 150, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
    },
    # Other models without extensive GridSearchCV for brevity in this loop,
    # but you can add param_grid for them if needed.
    "Logistic Regression": {"model": LogisticRegression(random_state=42, solver='liblinear')},
    "SVM": {"model": SVC(probability=True, random_state=42)},
    "Decision Tree": {"model": DecisionTreeClassifier(random_state=42)},
    "Gradient Boosting": {"model": GradientBoostingClassifier(random_state=42)}
}

# Dictionary to store results for each model
results = {}
best_estimators = {} # To store best models after tuning

plt.figure(figsize=(12, 8)) # Figure for Precision-Recall curves

for name, model_info in models_to_tune.items():
    print(f"\n--- Training and Evaluating {name} ---")
    model = model_info["model"]
    param_grid = model_info.get("param_grid")

    if param_grid:
        print(f"  Performing GridSearchCV for {name}...")
        grid_search = GridSearchCV(model, param_grid, scoring='f1', cv=3, n_jobs=-1)
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        best_estimators[name] = best_model
        print(f"  Best Hyperparameters for {name}: {grid_search.best_params_}")
    else:
        print(f"  Training {name} with default/specified parameters...")
        model.fit(X_train, y_train)
        best_model = model
        best_estimators[name] = best_model


    y_pred = best_model.predict(X_test)
    y_proba = None
    if hasattr(best_model, "predict_proba"):
        y_proba = best_model.predict_proba(X_test)[:, 1]
    elif name == "SVM" and hasattr(best_model, "decision_function"):
        y_proba = best_model.decision_function(X_test)

    report = classification_report(y_test, y_pred, output_dict=True)
    roc = roc_auc_score(y_test, y_proba) if y_proba is not None else "N/A"

    results[name] = {
        "Accuracy (%)": report["accuracy"] * 100,
        "Precision (%)": report["1"]["precision"] * 100,
        "Recall (%)": report["1"]["recall"] * 100,
        "F1 Score (%)": report["1"]["f1-score"] * 100,
        "ROC AUC (%)": roc * 100 if isinstance(roc, (int, float)) else roc
    }

    # --- Confusion Matrix ---
    cm = confusion_matrix(y_test, y_pred, labels=best_model.classes_ if hasattr(best_model, 'classes_') else [0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(cmap=plt.cm.Blues, ax=ax)
    ax.set_title(f'Confusion Matrix for {name}')
    plt.tight_layout()
    plt.show()

    # --- Precision-Recall Curves ---
    if y_proba is not None:
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        plt.figure(1) # Use the same figure for all PR curves for comparison
        plt.plot(recall, precision, lw=2, label=f'{name} PR Curve')
    else:
        print(f"  {name}: predict_proba not available for Precision-Recall curve.")

# Finalize Precision-Recall Plot
plt.figure(1)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves for Different Models")
plt.legend(loc="lower left")
plt.grid(True)
plt.tight_layout()
plt.show()

# 11. Display results table
results_df = pd.DataFrame(results).T.round(2)
print("\n📊 Model Performance Summary:\n")
print(results_df.sort_values(by="F1 Score (%)", ascending=False))

print("\nProject Features Implemented:")
print("- ✅ Data Cleaning (Boolean + Timestamp handling)")
print("- ✅ Categorical Encoding (Label Encoding)")
print("- ✅ Feature Scaling (Standard Scaler)")
print("- ✅ Class Imbalance Handling (SMOTE)")
print("- ✅ Feature Selection (Top 10 from Random Forest)")
print("- ✅ Model Tuning (Done for XGBoost and RandomForest using GridSearchCV)")
print("- ✅ Model Comparison (Logistic Regression, SVM, Decision Tree, Random Forest, Gradient Boosting, XGBoost)")
print("- ✅ Confusion Matrix Enabled")
print("- ✅ Precision-Recall Curves Enabled")