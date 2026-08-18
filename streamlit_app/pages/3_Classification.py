import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix

# Ensure streamlit_app directory is on path
if "__file__" in globals():
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
else:
    sys.path.append("streamlit_app")

from utils import (
    load_all_models,
    get_data_splits,
    apply_custom_styles,
    render_language_selector,
    render_sidebar_footer,
    render_section_header,
    ICONS,
    tr,
    is_id,
    FEATURES
)

st.set_page_config(
    page_title="Classification Results | MCU ROI Prediction",
    layout="wide"
)

apply_custom_styles()
render_language_selector()

# Header with Icon
st.markdown(render_section_header("target", tr("clf_title"), level="h1"), unsafe_allow_html=True)
st.markdown(f'<div class="sub-header" style="text-align:left; margin-bottom:1.5rem;">{tr("clf_subtitle")}</div>', unsafe_allow_html=True)

# Load Models & Data
models = load_all_models()
df, df_train, df_test, X_train, X_test, y_train_default, y_test_default, _, _ = get_data_splits()

lr_pipeline = models["lr_clf"]
dt_clf = models["dt_clf"]

# Threshold & Model Selectors
col_thresh, col_model = st.columns(2)
with col_thresh:
    selected_threshold = st.selectbox(
        tr("clf_threshold_label"),
        options=[250.0, 300.0, 400.0],
        index=1,
        format_func=lambda x: f"{int(x)}% ({'Agresif' if is_id() and x==250 else 'Aggressive' if x==250 else 'Standar' if is_id() and x==300 else 'Standard' if x==300 else 'Konservatif' if is_id() else 'Conservative'})"
    )

with col_model:
    selected_model_name = st.selectbox(
        tr("clf_model_label"),
        options=["Logistic Regression (L2)", "Decision Tree Classifier"],
        index=0
    )

# Compute binary target dynamically based on selected threshold
y_train_dyn = (df_train["roi_percentage"] > selected_threshold).astype(int)
y_test_dyn = (df_test["roi_percentage"] > selected_threshold).astype(int)

# Fit model or get predictions
active_model = lr_pipeline if "Logistic" in selected_model_name else dt_clf

# If threshold is 300% (pre-trained default) or re-fit on the fly
if selected_threshold == 300.0 and "Logistic" in selected_model_name:
    y_pred = active_model.predict(X_test)
    y_prob = active_model.predict_proba(X_test)[:, 1]
else:
    active_model.fit(X_train, y_train_dyn)
    y_pred = active_model.predict(X_test)
    y_prob = active_model.predict_proba(X_test)[:, 1]

# Calculate Evaluation Metrics
bal_acc = balanced_accuracy_score(y_test_dyn, y_pred)
f1 = f1_score(y_test_dyn, y_pred, average="macro")
try:
    roc_auc = roc_auc_score(y_test_dyn, y_prob)
except:
    roc_auc = 0.5

# Section 1: Metrics Cards using native st.metric
st.markdown(render_section_header("activity", tr("clf_metrics_header"), level="h3"), unsafe_allow_html=True)
m1, m2, m3 = st.columns(3)

with m1:
    st.metric(
        label="Balanced Accuracy",
        value=f"{bal_acc:.2%}",
        help="Akurasi berimbang untuk menangani ketidakseimbangan kelas pada test set" if is_id() else "Balanced accuracy accounting for class imbalance on test set"
    )
with m2:
    st.metric(
        label="F1-Score (Macro)",
        value=f"{f1:.4f}",
        help="Harmonic mean of precision and recall (Macro averaged)"
    )
with m3:
    st.metric(
        label="ROC-AUC Score",
        value=f"{roc_auc:.4f}",
        help="Area under the Receiver Operating Characteristic curve"
    )

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Section 2: Confusion Matrix & Prediction Probability Chart
col_cm, col_chart = st.columns([1, 1.2])

with col_cm:
    st.markdown(render_section_header("table", tr("clf_cm_header"), level="h3"), unsafe_allow_html=True)
    
    cm = confusion_matrix(y_test_dyn, y_pred)
    labels = ["Low/Mod ROI", "High ROI"]
    
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=labels,
        y=labels,
        labels=dict(
            x="Kelas Prediksi" if is_id() else "Predicted Class",
            y="Kelas Aktual" if is_id() else "Actual Class",
            color="Jumlah" if is_id() else "Count"
        ),
        color_continuous_scale="Blues",
        title=f"<b>{tr('clf_cm_title')}</b>"
    )
    fig_cm.update_layout(
        template="plotly_dark",
        height=420,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,20,30,0.6)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=30, r=30, t=50, b=30)
    )
    st.plotly_chart(fig_cm, use_container_width=True)

with col_chart:
    st.markdown(render_section_header("chart_bar", tr("clf_prob_chart_title"), level="h3"), unsafe_allow_html=True)
    
    df_prob = pd.DataFrame({
        "movie_title": df_test["movie_title"],
        "prob_high_roi": y_prob,
        "actual_class": ["High ROI" if v == 1 else "Low/Mod ROI" for v in y_test_dyn],
        "pred_class": ["High ROI" if v == 1 else "Low/Mod ROI" for v in y_pred]
    }).sort_values("prob_high_roi", ascending=True)
    
    fig_prob = px.bar(
        df_prob,
        x="prob_high_roi",
        y="movie_title",
        orientation="h",
        color="actual_class",
        color_discrete_map={"High ROI": "#00E676", "Low/Mod ROI": "#FF1744"},
        labels={
            "prob_high_roi": "Probabilitas High ROI" if is_id() else "High ROI Probability",
            "movie_title": "Judul Film" if is_id() else "Movie",
            "actual_class": "Kelas Aktual" if is_id() else "Actual Class"
        },
        title=f"<b>{tr('clf_prob_chart_title')}</b>"
    )
    fig_prob.add_vline(x=0.5, line_dash="dash", line_color="white", annotation_text="Decision Threshold (0.5)")
    fig_prob.update_layout(
        template="plotly_dark",
        height=420,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,20,30,0.6)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=30, r=30, t=50, b=30)
    )
    st.plotly_chart(fig_prob, use_container_width=True)

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Section 3: Detailed Prediction Table
st.markdown(render_section_header("table", tr("clf_table_header"), level="h3"), unsafe_allow_html=True)

test_results_df = pd.DataFrame({
    "movie_title": df_test["movie_title"],
    "production_budget": df_test["production_budget_millions"].apply(lambda x: f"${x:,.1f}M"),
    "worldwide_box_office": df_test["worldwide_box_office_millions"].apply(lambda x: f"${x:,.1f}M"),
    "roi_percentage": df_test["roi_percentage"].apply(lambda x: f"{x:.1f}%"),
    "actual_high_roi": ["High ROI" if v == 1 else "Low/Mod ROI" for v in y_test_dyn],
    "predicted_high_roi": ["High ROI" if v == 1 else "Low/Mod ROI" for v in y_pred],
    "predicted_probability": [f"{p:.1%}" for p in y_prob],
    "status": [("BENAR" if is_id() else "CORRECT") if act == pr else ("SALAH" if is_id() else "INCORRECT") for act, pr in zip(y_test_dyn, y_pred)]
})

st.dataframe(
    test_results_df,
    use_container_width=True,
    column_config={
        "movie_title": "Judul Film" if is_id() else "Movie Title",
        "production_budget": "Anggaran ($M)" if is_id() else "Budget ($M)",
        "worldwide_box_office": "Box Office Global ($M)" if is_id() else "Box Office ($M)",
        "roi_percentage": "ROI Aktual (%)" if is_id() else "Actual ROI (%)",
        "actual_high_roi": "Target Aktual" if is_id() else "Actual Target",
        "predicted_high_roi": "Target Prediksi" if is_id() else "Predicted Target",
        "predicted_probability": "Probabilitas High ROI" if is_id() else "High ROI Prob",
        "status": "Status Evaluasi" if is_id() else "Evaluation Status"
    }
)

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Section 4: Threshold Sensitivity Curve
st.markdown(render_section_header("trend_up", tr("clf_sensitivity_header"), level="h3"), unsafe_allow_html=True)
st.write(tr("clf_sensitivity_desc"))

sensitivity_data = [
    {"Threshold": "250% (Agresif)" if is_id() else "250% (Aggressive)", "Balanced Accuracy": 0.5000, "F1-Macro": 0.4444, "ROC-AUC": 0.7000},
    {"Threshold": "300% (Standar)" if is_id() else "300% (Standard)", "Balanced Accuracy": 0.6250, "F1-Macro": 0.5897, "ROC-AUC": 0.7083},
    {"Threshold": "400% (Konservatif)" if is_id() else "400% (Conservative)", "Balanced Accuracy": 0.8125, "F1-Macro": 0.7179, "ROC-AUC": 0.8125},
]
sens_df = pd.DataFrame(sensitivity_data)

fig_sens = px.line(
    sens_df,
    x="Threshold",
    y=["Balanced Accuracy", "F1-Macro", "ROC-AUC"],
    markers=True,
    title=f"<b>{tr('clf_sensitivity_title')}</b>",
    labels={"value": "Skor" if is_id() else "Score", "variable": "Metrik" if is_id() else "Metric"}
)
fig_sens.update_layout(
    template="plotly_dark",
    height=400,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(18,20,30,0.6)",
    font=dict(family="Plus Jakarta Sans, sans-serif"),
    margin=dict(l=30, r=30, t=50, b=30)
)
st.plotly_chart(fig_sens, use_container_width=True)

render_sidebar_footer()
