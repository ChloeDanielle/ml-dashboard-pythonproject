import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


def build_models(params: dict) -> dict:
    """Build all 5 models with given hyperparameters."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            C=params.get("lr_C", 1.0),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=params.get("rf_n_estimators", 100),
            max_depth=params.get("rf_max_depth", None),
            random_state=42,
        ),
        "SVM": SVC(
            C=params.get("svm_C", 1.0),
            kernel=params.get("svm_kernel", "rbf"),
            probability=True,
            random_state=42,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=params.get("knn_k", 5),
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=params.get("gb_n_estimators", 100),
            learning_rate=params.get("gb_learning_rate", 0.1),
            random_state=42,
        ),
    }


def train_all(X_train, X_test, y_train, y_test, params: dict) -> dict:
    """Train all models and return predictions + probabilities."""
    models = build_models(params)
    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

        feature_importances = None
        if hasattr(model, "feature_importances_"):
            feature_importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            feature_importances = np.abs(model.coef_).mean(axis=0) if model.coef_.ndim > 1 else np.abs(model.coef_[0])

        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "feature_importances": feature_importances,
        }

    return results