import pandas as pd
import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATASETS = {
    "🌸 Iris": "iris",
    "🍷 Wine": "wine",
    "🔬 Breast Cancer": "breast_cancer",
}


def load_dataset(name: str):
    """Load a built-in sklearn dataset and return (X, y, feature_names, target_names)."""
    loaders = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer,
    }
    dataset = loaders[name](as_frame=True)
    X = dataset.frame.drop(columns=["target"]).copy(deep=True)
    y = dataset.target.copy(deep=True)
    feature_names = list(X.columns)
    target_names = list(dataset.target_names)
    return X, y, feature_names, target_names


def get_dataset_stats(X: pd.DataFrame, y: pd.Series, target_names: list) -> dict:
    """Return summary stats for display."""
    class_counts = y.value_counts().sort_index()
    return {
        "rows": len(X),
        "features": len(X.columns),
        "classes": len(target_names),
        "class_distribution": {target_names[i]: int(class_counts[i]) for i in range(len(target_names))},
        "missing_values": int(X.isnull().sum().sum()),
        "feature_names": list(X.columns),
    }


def split_and_scale(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """Split data and apply StandardScaler."""
    X_safe = X.copy(deep=True)
    y_safe = y.copy(deep=True)
    y_stratify = np.array(y_safe, copy=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X_safe,
        y_safe,
        test_size=test_size,
        random_state=random_state,
        stratify=y_stratify,
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, X_train, X_test
