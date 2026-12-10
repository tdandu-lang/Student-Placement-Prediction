import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

DATA_FILE = "student_placement.csv"
MODEL_FILE = "placement_model.pkl"

FEATURES = [
    "cgpa",
    "aptitude_score",
    "technical_score",
    "communication_score",
    "internship",
    "projects",
    "backlogs",
]
TARGET = "placement_status"

def main():
    data = pd.read_csv(DATA_FILE)

    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    X = data[FEATURES]
    y = data[TARGET].astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "The target column must contain both 0 and 1 labels."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")
    print("\nClassification report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    joblib.dump(model, MODEL_FILE)
    print(f"\nSaved trained model to {MODEL_FILE}")

if __name__ == "__main__":
    main()
