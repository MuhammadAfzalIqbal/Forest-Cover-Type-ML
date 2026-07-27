"""
Trains all 6 models from the original notebook, evaluates them,
picks the best-accuracy one, and saves everything the Streamlit
app needs to run without retraining:

  - model.pkl        -> best trained model (+ scaler if it needs scaled input)
  - stats.json       -> accuracies, feature importances, correlation matrix,
                         confusion matrix, class distribution, elevation stats
  - feature_names.json

Run this once locally: `python train.py`
"""
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

RANDOM_STATE = 42
COVER_TYPE_NAMES = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz",
}

print("Loading data...")
df = pd.read_csv("covtype.csv")

# --- cleaning (same as notebook) ---
df = df.reset_index(drop=True)
Q1 = df["Elevation"].quantile(0.25)
Q3 = df["Elevation"].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
elevation_before = df["Elevation"].copy()
df["Elevation"] = df["Elevation"].clip(lower, upper)

X = df.drop("Cover_Type", axis=1)
Y = df["Cover_Type"]
feature_names = list(X.columns)

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = {}
models = {}

print("Training Logistic Regression...")
m = LogisticRegression(max_iter=1000)
m.fit(X_train, Y_train)
results["Logistic Regression"] = accuracy_score(Y_test, m.predict(X_test))
models["Logistic Regression"] = {"model": m, "needs_scaling": False}

print("Training Decision Tree...")
m = DecisionTreeClassifier(
    random_state=RANDOM_STATE, max_depth=40, min_samples_split=4, min_samples_leaf=1
)
m.fit(X_train, Y_train)
results["Decision Tree"] = accuracy_score(Y_test, m.predict(X_test))
models["Decision Tree"] = {"model": m, "needs_scaling": False}

print("Training Random Forest...")
m = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_estimators=300,
    max_depth=40,
    min_samples_split=4,
    min_samples_leaf=1,
    max_features="sqrt",
)
m.fit(X_train, Y_train)
results["Random Forest"] = accuracy_score(Y_test, m.predict(X_test))
models["Random Forest"] = {"model": m, "needs_scaling": False}

print("Training Gradient Boosting...")
m = GradientBoostingClassifier(
    random_state=RANDOM_STATE, n_estimators=200, learning_rate=0.2, max_depth=4, subsample=0.8
)
m.fit(X_train, Y_train)
results["Gradient Boosting"] = accuracy_score(Y_test, m.predict(X_test))
models["Gradient Boosting"] = {"model": m, "needs_scaling": False}

print("Training SVC...")
m = SVC(C=10, kernel="rbf", gamma="scale", probability=True)
m.fit(X_train_scaled, Y_train)
results["Support Vector Classifier"] = accuracy_score(Y_test, m.predict(X_test_scaled))
models["Support Vector Classifier"] = {"model": m, "needs_scaling": True}

print("Training KNN...")
m = KNeighborsClassifier(n_neighbors=5, weights="distance", metric="manhattan")
m.fit(X_train_scaled, Y_train)
results["K-Nearest Neighbors"] = accuracy_score(Y_test, m.predict(X_test_scaled))
models["K-Nearest Neighbors"] = {"model": m, "needs_scaling": True}

# --- pick best ---
best_name = max(results, key=results.get)
best = models[best_name]
print(f"\nBest model: {best_name} (accuracy={results[best_name]:.4f})")

# confusion matrix for the best model
if best["needs_scaling"]:
    y_pred_best = best["model"].predict(X_test_scaled)
else:
    y_pred_best = best["model"].predict(X_test)
labels_sorted = sorted(Y.unique().tolist())
cm = confusion_matrix(Y_test, y_pred_best, labels=labels_sorted).tolist()

# feature importance (only tree-based models have it)
feature_importance = None
if hasattr(best["model"], "feature_importances_"):
    feature_importance = dict(
        sorted(
            zip(feature_names, best["model"].feature_importances_.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
    )

# --- save model bundle ---
bundle = {
    "model": best["model"],
    "scaler": scaler if best["needs_scaling"] else None,
    "needs_scaling": best["needs_scaling"],
    "model_name": best_name,
    "feature_names": feature_names,
}
with open("model.pkl", "wb") as f:
    pickle.dump(bundle, f)

# --- save stats for the analytics page ---
numeric_cols = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]

stats = {
    "model_name": best_name,
    "accuracies": results,
    "confusion_matrix": cm,
    "confusion_labels": [COVER_TYPE_NAMES.get(l, l) for l in labels_sorted],
    "feature_importance": feature_importance,
    "correlation_matrix": df[numeric_cols].corr().round(3).to_dict(),
    "class_distribution": {
        COVER_TYPE_NAMES.get(int(k), int(k)): int(v)
        for k, v in Y.value_counts().sort_index().items()
    },
    "elevation_box": {
        "min": float(elevation_before.min()),
        "q1": float(elevation_before.quantile(0.25)),
        "median": float(elevation_before.median()),
        "q3": float(elevation_before.quantile(0.75)),
        "max": float(elevation_before.max()),
        "outliers_clipped": int(((elevation_before < lower) | (elevation_before > upper)).sum()),
    },
    "hillshade_sample": df[["Hillshade_9am", "Hillshade_3pm"]].sample(
        min(1000, len(df)), random_state=RANDOM_STATE
    ).to_dict(orient="list"),
    "feature_ranges": {
        col: {"min": float(X[col].min()), "max": float(X[col].max()), "mean": float(X[col].mean())}
        for col in numeric_cols
    },
    "cover_type_names": COVER_TYPE_NAMES,
    "n_rows": int(len(df)),
}

with open("stats.json", "w") as f:
    json.dump(stats, f, indent=2)

with open("feature_names.json", "w") as f:
    json.dump(feature_names, f, indent=2)

print("\nSaved model.pkl, stats.json, feature_names.json")
print("Accuracies:", json.dumps(results, indent=2))
