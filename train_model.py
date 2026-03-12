import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Dummy dataset generator (replace with real CSV if you have)
def generate_dataset():
    data = pd.DataFrame({
        "age": np.random.randint(20, 70, 300),
        "bmi": np.random.uniform(18, 35, 300),
        "bp": np.random.randint(80, 180, 300),
        "glucose": np.random.randint(70, 200, 300),
        "cholesterol": np.random.randint(150, 300, 300),
        "target": np.random.randint(0, 2, 300)
    })
    return data


datasets = [
    "heart_disease",
    "diabetes",
    "obesity",
    "metabolic_syndrome",
    "hypertension"
]

for name in datasets:
    print(f"\nTraining model for {name}")

    df = generate_dataset()

    X = df.drop("target", axis=1)
    y = df["target"]

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier())
    ])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    accuracy = cross_val_score(pipeline, X, y, cv=skf, scoring='accuracy')
    print("Average Accuracy:", round(np.mean(accuracy), 4))

    pipeline.fit(X, y)

    joblib.dump(pipeline, f"models/{name}_model.pkl")

print("\nAll models trained and saved successfully.")