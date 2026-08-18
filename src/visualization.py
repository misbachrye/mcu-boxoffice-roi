"""
Visualization Utilities Module
Standardized plotting routines with clean aesthetics for EDA, model evaluations,
and business decision analysis.
"""

from typing import List, Optional
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


# Set default clean aesthetic
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 120


def plot_confusion_matrix(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    title: str = "Confusion Matrix", 
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot formatted confusion matrix with percentages and counts.
    """
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        cbar=False,
        xticklabels=['Low ROI (<=300%)', 'High ROI (>300%)'],
        yticklabels=['Low ROI (<=300%)', 'High ROI (>300%)'],
        ax=ax
    )
    ax.set_title(title, fontsize=12, pad=12, fontweight='bold')
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("Actual Label", fontsize=10)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    return fig


def plot_actual_vs_predicted(
    y_true: pd.Series, 
    y_pred: np.ndarray, 
    labels: Optional[pd.Series] = None, 
    title: str = "Actual vs. Predicted Box Office ($M)",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Scatter plot comparing ground truth box office to predicted values with identity line.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.scatter(y_true, y_pred, color="#1f77b4", edgecolor='black', s=80, alpha=0.8, zorder=3)
    
    # 45-degree identity line
    min_val = min(y_true.min(), y_pred.min()) * 0.9
    max_val = max(y_true.max(), y_pred.max()) * 1.1
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label="Perfect Prediction (y=x)", zorder=2)
    
    if labels is not None:
        for x, y, label in zip(y_true, y_pred, labels):
            ax.annotate(
                label, (x, y), 
                xytext=(5, 4), 
                textcoords='offset points', 
                fontsize=8, 
                alpha=0.85
            )
            
    ax.set_title(title, fontsize=12, pad=12, fontweight='bold')
    ax.set_xlabel("Actual Worldwide Box Office ($ Millions)", fontsize=10)
    ax.set_ylabel("Predicted Worldwide Box Office ($ Millions)", fontsize=10)
    ax.legend(loc="upper left")
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame, 
    columns: Optional[List[str]] = None, 
    title: str = "Correlation Heatmap",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot correlation heatmap for selected continuous variables.
    """
    data = df[columns] if columns else df.select_dtypes(include=[np.number])
    corr = data.corr(method='pearson')
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr, 
        annot=True, 
        fmt=".2f", 
        cmap="coolwarm", 
        vmin=-1, 
        vmax=1, 
        center=0,
        square=True, 
        linewidths=0.5, 
        ax=ax
    )
    ax.set_title(title, fontsize=13, pad=15, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    return fig
