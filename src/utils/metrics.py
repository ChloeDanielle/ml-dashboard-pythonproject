import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def compute_metrics(y_test, results: dict, n_classes: int) -> pd.DataFrame:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC for all models."""
    rows = []
    avg = "binary" if n_classes == 2 else "weighted"

    for name, res in results.items():
        y_pred = res["y_pred"]
        y_proba = res["y_proba"]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average=avg, zero_division=0)
        rec = recall_score(y_test, y_pred, average=avg, zero_division=0)
        f1 = f1_score(y_test, y_pred, average=avg, zero_division=0)

        auc = None
        if y_proba is not None:
            try:
                if n_classes == 2:
                    auc = roc_auc_score(y_test, y_proba[:, 1])
                else:
                    auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
            except Exception:
                auc = None

        rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1 Score": round(f1, 4),
            "ROC-AUC": round(auc, 4) if auc is not None else "N/A",
        })

    return pd.DataFrame(rows).set_index("Model")


def get_confusion_matrix(y_test, y_pred, target_names: list):
    """Return confusion matrix as DataFrame."""
    cm = confusion_matrix(y_test, y_pred)
    return pd.DataFrame(cm, index=target_names, columns=target_names)


def get_roc_data(y_test, results: dict, n_classes: int, target_names: list) -> dict:
    """Return ROC curve data per model."""
    roc_data = {}

    for name, res in results.items():
        y_proba = res["y_proba"]
        if y_proba is None:
            continue
        try:
            if n_classes == 2:
                fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
                auc = roc_auc_score(y_test, y_proba[:, 1])
                roc_data[name] = {"fpr": fpr, "tpr": tpr, "auc": auc}
            else:
                classes = sorted(y_test.unique())
                y_bin = label_binarize(y_test, classes=classes)
                model_roc = {}
                for i, cls in enumerate(classes):
                    fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
                    auc = roc_auc_score(y_bin[:, i], y_proba[:, i])
                    model_roc[target_names[i]] = {"fpr": fpr, "tpr": tpr, "auc": auc}
                roc_data[name] = model_roc
        except Exception:
            pass

    return roc_data