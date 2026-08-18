"""
Models & Evaluation Utilities Module
Provides standardized evaluation routines for classification and regression tasks
as well as cross-validation helpers tailored for small datasets (LOOCV).
"""

from typing import Dict, Any, Union, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    confusion_matrix,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)
from sklearn.model_selection import LeaveOneOut, cross_val_score


def evaluate_classifier(model: Any, X_test: Union[pd.DataFrame, np.ndarray], y_test: Union[pd.Series, np.ndarray]) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics on testing data.
    """
    y_pred = model.predict(X_test)
    
    metrics = {
        'balanced_accuracy': float(balanced_accuracy_score(y_test, y_pred)),
        'f1_macro': float(f1_score(y_test, y_pred, average='macro', zero_division=0)),
        'precision_macro': float(precision_score(y_test, y_pred, average='macro', zero_division=0)),
        'recall_macro': float(recall_score(y_test, y_pred, average='macro', zero_division=0)),
    }
    
    # Calculate ROC-AUC if probability estimates are available
    if hasattr(model, "predict_proba"):
        try:
            y_prob = model.predict_proba(X_test)[:, 1]
            metrics['roc_auc'] = float(roc_auc_score(y_test, y_prob))
        except Exception:
            metrics['roc_auc'] = np.nan
    elif hasattr(model, "decision_function"):
        try:
            y_score = model.decision_function(X_test)
            metrics['roc_auc'] = float(roc_auc_score(y_test, y_score))
        except Exception:
            metrics['roc_auc'] = np.nan
    else:
        metrics['roc_auc'] = np.nan
        
    return metrics


def evaluate_regressor(model: Any, X_test: Union[pd.DataFrame, np.ndarray], y_test: Union[pd.Series, np.ndarray]) -> Dict[str, float]:
    """
    Compute regression error and goodness-of-fit metrics (MAE, RMSE, R2).
    """
    y_pred = model.predict(X_test)
    
    return {
        'mae': float(mean_absolute_error(y_test, y_pred)),
        'rmse': float(root_mean_squared_error(y_test, y_pred)),
        'r2': float(r2_score(y_test, y_pred))
    }


def run_loocv(model_pipeline: Any, X_train: pd.DataFrame, y_train: pd.Series, scoring: str = 'balanced_accuracy') -> Tuple[float, float]:
    """
    Run Leave-One-Out Cross-Validation (LOOCV) on training data.
    Returns (mean_score, std_score).
    """
    loo = LeaveOneOut()
    scores = cross_val_score(model_pipeline, X_train, y_train, cv=loo, scoring=scoring)
    return float(np.mean(scores)), float(np.std(scores))
