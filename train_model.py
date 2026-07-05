from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# EduInsight
# AI & ML-Based Educational Decision Support System
# ---------------------------------------------------------

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

# Create project folders automatically
Path("data").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

print("=" * 60)
print("EDUINSIGHT - MODEL TRAINING PIPELINE")
print("=" * 60)

# ---------------------------------------------------------
# 1. GENERATE SYNTHETIC DATASET
# ---------------------------------------------------------
# Academic prototype dataset.
# No real student personal data is used.

n_students = 1200

df = pd.DataFrame({
    "attendance": np.clip(
        rng.normal(76, 15, n_students), 25, 100
    ).round(1),

    "assignment_score": np.clip(
        rng.normal(68, 17, n_students), 10, 100
    ).round(1),

    "quiz_score": np.clip(
        rng.normal(65, 18, n_students), 5, 100
    ).round(1),

    "previous_score": np.clip(
        rng.normal(67, 16, n_students), 10, 100
    ).round(1),

    "study_hours": np.clip(
        rng.normal(11, 6, n_students), 0, 35
    ).round(1),

    "participation": np.clip(
        np.rint(rng.normal(6, 2.2, n_students)),
        0,
        10
    ).astype(int),

    "internet_access": rng.binomial(
        1, 0.82, n_students
    ),

    "extracurricular": rng.binomial(
        1, 0.55, n_students
    )
})

# ---------------------------------------------------------
# 2. CREATE PERFORMANCE INDEX
# ---------------------------------------------------------

performance_index = (
    0.22 * df["attendance"]
    + 0.18 * df["assignment_score"]
    + 0.18 * df["quiz_score"]
    + 0.22 * df["previous_score"]
    + 0.70 * df["study_hours"]
    + 1.20 * df["participation"]
    + 2.0 * df["internet_access"]
    + 1.0 * df["extracurricular"]
    + rng.normal(0, 5, n_students)
)

# ---------------------------------------------------------
# 3. CREATE TARGET CLASSES
# ---------------------------------------------------------

df["performance_level"] = pd.cut(
    performance_index,
    bins=[
        -np.inf,
        52,
        68,
        82,
        np.inf
    ],
    labels=[
        "At Risk",
        "Average",
        "Good",
        "Excellent"
    ]
).astype(str)

# Save dataset
dataset_path = Path("data/student_performance.csv")
df.to_csv(dataset_path, index=False)

print(f"\nDataset created successfully.")
print(f"Total student records: {len(df)}")
print(f"Dataset saved at: {dataset_path}")

print("\nPerformance Class Distribution:")
print(df["performance_level"].value_counts())

# ---------------------------------------------------------
# 4. DEFINE FEATURES AND TARGET
# ---------------------------------------------------------

features = [
    "attendance",
    "assignment_score",
    "quiz_score",
    "previous_score",
    "study_hours",
    "participation",
    "internet_access",
    "extracurricular"
]

target = "performance_level"

X = df[features]
y = df[target]

# ---------------------------------------------------------
# 5. TRAIN-TEST SPLIT
# ---------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ---------------------------------------------------------
# 6. RANDOM FOREST MODEL
# ---------------------------------------------------------

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Model training completed.")

# ---------------------------------------------------------
# 7. MODEL EVALUATION
# ---------------------------------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

report = classification_report(
    y_test,
    predictions,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_
)

print("\n" + "=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)

print(f"\nAccuracy: {accuracy:.4f}")
print(f"Accuracy Percentage: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(report)

print("\nClass Order:")
print(list(model.classes_))

print("\nConfusion Matrix:")
print(matrix)

# ---------------------------------------------------------
# 8. FEATURE IMPORTANCE
# ---------------------------------------------------------

feature_importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values(
    by="importance",
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance)

# ---------------------------------------------------------
# 9. SAVE MODEL
# ---------------------------------------------------------

model_path = Path(
    "models/student_performance_model.pkl"
)

joblib.dump(
    model,
    model_path
)

# ---------------------------------------------------------
# 10. SAVE EVALUATION RESULTS
# ---------------------------------------------------------

evaluation_path = Path(
    "results/model_evaluation.txt"
)

with open(
    evaluation_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "EDUINSIGHT MODEL EVALUATION\n"
    )

    file.write(
        "=" * 50 + "\n\n"
    )

    file.write(
        f"Accuracy: {accuracy:.4f}\n"
    )

    file.write(
        f"Accuracy Percentage: "
        f"{accuracy * 100:.2f}%\n\n"
    )

    file.write(
        "Classification Report:\n"
    )

    file.write(report)

    file.write(
        "\n\nClass Order:\n"
    )

    file.write(
        str(list(model.classes_))
    )

    file.write(
        "\n\nConfusion Matrix:\n"
    )

    file.write(
        str(matrix)
    )

# Save feature importance
feature_importance.to_csv(
    "results/feature_importance.csv",
    index=False
)

# ---------------------------------------------------------
# 11. COMPLETION MESSAGE
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"\nModel saved at: {model_path}")
print(
    "Evaluation saved at: "
    "results/model_evaluation.txt"
)
print(
    "Feature importance saved at: "
    "results/feature_importance.csv"
)

print("\nEduInsight is ready for application integration.")
