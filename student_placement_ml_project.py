# Student Placement ML Project
# 5,000 rows / 12 columns: 2 classifiers, Multiple Linear Regression, and K-Means.
# The dataset is synthetic and for educational practice only.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score, silhouette_score
)

df = pd.read_csv("student_placement_dataset_5000.csv")
print("Dataset shape:", df.shape)
print(df.head())
print("\\nMissing values:\\n", df.isnull().sum())

numeric_features = [
    "Age", "Study_Hours_Per_Day", "Attendance_Percent", "Internal_Marks",
    "Assignment_Marks", "Backlogs", "Communication_Score"
]
categorical_features = ["Gender", "Degree", "Internship_Experience"]
features = numeric_features + categorical_features

def make_preprocessor(scale_numeric=True):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric_features),
        ("cat", Pipeline(categorical_steps), categorical_features)
    ])

# ==========================================================
# 1. CLASSIFICATION MODEL 1: LOGISTIC REGRESSION
# 2. CLASSIFICATION MODEL 2: RANDOM FOREST CLASSIFIER
# Target: Placement_Status (Placed / Not Placed)
# ==========================================================
X_cls = df[features]
y_cls = df["Placement_Status"]
X_train, X_test, y_train, y_test = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls
)

classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest Classifier": RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
}

print("\\n========== CLASSIFICATION RESULTS ==========")
for name, estimator in classifiers.items():
    model = Pipeline([
        ("preprocessor", make_preprocessor(scale_numeric=True)),
        ("model", estimator)
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\\n--- {name} ---")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("Precision (macro):", round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4))
    print("Recall (macro):", round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4))
    print("F1-score (macro):", round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4))
    print("Confusion Matrix [Not Placed, Placed]:")
    print(confusion_matrix(y_test, y_pred, labels=["Not Placed", "Placed"]))
    print("Classification Report:\\n", classification_report(y_test, y_pred, zero_division=0))

# ==========================================================
# 3. MULTIPLE LINEAR REGRESSION
# Target: Salary_LPA, for placed students only.
# Uses several numeric and categorical input features.
# ==========================================================
placed_df = df[df["Placement_Status"] == "Placed"].copy()
X_reg = placed_df[features]
y_reg = placed_df["Salary_LPA"]
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg_model = Pipeline([
    ("preprocessor", make_preprocessor(scale_numeric=False)),
    ("model", LinearRegression())
])
reg_model.fit(X_train_r, y_train_r)
y_pred_r = reg_model.predict(X_test_r)

mae = mean_absolute_error(y_test_r, y_pred_r)
mse = mean_squared_error(y_test_r, y_pred_r)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_r, y_pred_r)
n_test = len(y_test_r)
p = reg_model.named_steps["preprocessor"].transform(X_test_r).shape[1]
adjusted_r2 = 1 - (1-r2)*(n_test-1)/(n_test-p-1) if n_test > p+1 else float("nan")

print("\\n========== MULTIPLE LINEAR REGRESSION ==========")
print("Inputs:", features)
print("Target: Salary_LPA (placed students only)")
print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2:", round(r2, 4))
print("Adjusted R2:", round(adjusted_r2, 4) if np.isfinite(adjusted_r2) else "undefined")

# ==========================================================
# 4. K-MEANS CLUSTERING
# No target labels are used to create clusters.
# Exclude Placement_Status and Salary_LPA from clustering.
# ==========================================================
X_cluster = df[features]
cluster_preprocessor = make_preprocessor(scale_numeric=True)
X_cluster_ready = cluster_preprocessor.fit_transform(X_cluster)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_cluster_ready)
df["Cluster"] = cluster_labels

print("\\n========== K-MEANS CLUSTERING ==========")
print("Number of clusters (K):", 3)
print("Cluster counts:\\n", df["Cluster"].value_counts().sort_index())
print("Silhouette Score:", round(silhouette_score(X_cluster_ready, cluster_labels), 4))
print("Centroids are in transformed feature space; shape:", kmeans.cluster_centers_.shape)

# PCA makes the many processed features visible in a 2D plot.
pca = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(X_cluster_ready.toarray() if hasattr(X_cluster_ready, "toarray") else X_cluster_ready)
plt.figure(figsize=(7, 5))
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=cluster_labels, cmap="viridis", s=18)
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title("K-Means Clustering (K=3), shown using PCA")
plt.tight_layout()
plt.show()

# Classification target distribution chart
df["Placement_Status"].value_counts().plot(kind="bar")
plt.title("Placement Status Distribution")
plt.xlabel("Placement Status")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.show()

# Salary distribution among placed students
placed_df["Salary_LPA"].plot(kind="hist", bins=20, edgecolor="black")
plt.title("Salary Distribution (Placed Students)")
plt.xlabel("Salary (LPA)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()
