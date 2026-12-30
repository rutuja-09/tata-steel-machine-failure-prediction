"""Check how much the models depend on the failure-type columns.

Input:  train.csv in this folder
Output: scores printed for a simple rule and three models, with and without
        TWF, HDF, PWF, OSF and RNF. Uses the notebook's split (seed 42).
"""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
SENSORS = [
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]",
]


def show(name, actual, predicted):
    print(f"{name:40} accuracy {accuracy_score(actual, predicted):.4f}"
          f"  precision {precision_score(actual, predicted, zero_division=0):.4f}"
          f"  recall {recall_score(actual, predicted):.4f}"
          f"  F1 {f1_score(actual, predicted):.4f}")


data = pd.read_csv(Path(__file__).with_name("train.csv"))
X = data[["Type"] + SENSORS + FLAGS].copy()
y = data["Machine failure"]
X["Type"] = LabelEncoder().fit_transform(X["Type"])
X[SENSORS] = StandardScaler().fit_transform(X[SENSORS])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

show("Always predict no failure", y_test, [0] * len(y_test))
show("Rule: TWF, HDF, PWF or OSF is set", y_test, X_test[FLAGS[:4]].any(axis=1).astype(int))

for label, columns in [("all columns", list(X)), ("without flags", ["Type"] + SENSORS)]:
    for name, model in [
        ("Random Forest", RandomForestClassifier(random_state=42)),
        ("Decision Tree", DecisionTreeClassifier(random_state=42)),
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
    ]:
        model.fit(X_train[columns], y_train)
        show(f"{name}, {label}", y_test, model.predict(X_test[columns]))
