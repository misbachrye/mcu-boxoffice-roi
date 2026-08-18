import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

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
    page_title="Regression Results | MCU ROI Prediction",
    layout="wide"
)

apply_custom_styles()
render_language_selector()

# Header with Icon
st.markdown(render_section_header("trend_up", tr("reg_title"), level="h1"), unsafe_allow_html=True)
st.markdown(f'<div class="sub-header" style="text-align:left; margin-bottom:1.5rem;">{tr("reg_subtitle")}</div>', unsafe_allow_html=True)

# Load Data & Models
models = load_all_models()
df, df_train, df_test, X_train, X_test, _, _, y_train_reg, y_test_reg = get_data_splits()

ridge_pipe = models["ridge_reg"]
lasso_pipe = models["lasso_reg"]
dt_reg = models["dt_reg"]

# Model Selector
selected_model_key = st.selectbox(
    tr("reg_select_model"),
    options=["Ridge Regression (L2)", "Lasso Regression (L1)", "Decision Tree Regressor"],
    index=0
)

# Active Model Selection
if "Ridge" in selected_model_key:
    active_reg = ridge_pipe
elif "Lasso" in selected_model_key:
    active_reg = lasso_pipe
else:
    active_reg = dt_reg

y_pred_reg = active_reg.predict(X_test)

# Calculate Metrics
mae = mean_absolute_error(y_test_reg, y_pred_reg)
rmse = root_mean_squared_error(y_test_reg, y_pred_reg)
r2 = r2_score(y_test_reg, y_pred_reg)

# Section 1: Metrics Cards using native st.metric
st.markdown(render_section_header("activity", tr("reg_metrics_header"), level="h3"), unsafe_allow_html=True)
m1, m2, m3 = st.columns(3)

with m1:
    st.metric(
        label="Mean Absolute Error (MAE)",
        value=f"${mae:,.2f}M",
        help="Rata-rata kesalahan absolut prediksi pendapatan global ($M USD)" if is_id() else "Average absolute error in box office prediction ($M USD)"
    )
with m2:
    st.metric(
        label="Root Mean Squared Error (RMSE)",
        value=f"${rmse:,.2f}M",
        help="Akar rata-rata kuadrat kesalahan prediksi" if is_id() else "Root mean squared error penalizing larger deviations"
    )
with m3:
    st.metric(
        label="Koefisien Determinasi (R²)",
        value=f"{r2:.4f}",
        help="Proporsi varians target yang berhasil dijelaskan oleh model" if is_id() else "Proportion of variance in test set explained by model"
    )

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Section 2: Scatter Actual vs Predicted & Residual Bar Chart
col_scat, col_res = st.columns(2)

with col_scat:
    st.markdown(render_section_header("target", tr("reg_scatter_header"), level="h3"), unsafe_allow_html=True)
    
    df_scat = pd.DataFrame({
        "movie_title": df_test["movie_title"],
        "actual": y_test_reg,
        "predicted": y_pred_reg,
        "phase_number": df_test["phase_number"]
    })
    
    fig_scat = px.scatter(
        df_scat,
        x="actual",
        y="predicted",
        color="phase_number",
        hover_name="movie_title",
        hover_data={"actual": ":$.1fM", "predicted": ":$.1fM"},
        labels={
            "actual": "Box Office Aktual ($M)" if is_id() else "Actual Box Office ($M)",
            "predicted": "Box Office Prediksi ($M)" if is_id() else "Predicted Box Office ($M)",
            "phase_number": "Fase" if is_id() else "Phase"
        },
        title=f"<b>{tr('reg_scatter_title')}</b>",
        color_continuous_scale="Reds"
    )
    # 45-degree diagonal reference line
    max_val = max(df_scat["actual"].max(), df_scat["predicted"].max()) + 200
    fig_scat.add_shape(
        type="line",
        x0=0, y0=0, x1=max_val, y1=max_val,
        line=dict(color="white", dash="dash", width=1.5)
    )
    fig_scat.update_layout(
        template="plotly_dark",
        height=430,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,20,30,0.6)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=30, r=30, t=50, b=30)
    )
    st.plotly_chart(fig_scat, use_container_width=True)

with col_res:
    st.markdown(render_section_header("chart_bar", tr("reg_residual_header"), level="h3"), unsafe_allow_html=True)
    
    residuals = y_pred_reg - y_test_reg
    df_res = pd.DataFrame({
        "movie_title": df_test["movie_title"],
        "residual": residuals,
        "color": ["#00E676" if r >= 0 else "#FF1744" for r in residuals]
    }).sort_values("residual", ascending=True)
    
    fig_res = px.bar(
        df_res,
        x="residual",
        y="movie_title",
        orientation="h",
        color="residual",
        color_continuous_scale="RdYlGn",
        labels={
            "residual": "Residual Error ($M)",
            "movie_title": "Judul Film" if is_id() else "Movie"
        },
        title=f"<b>{tr('reg_residual_title')}</b>"
    )
    fig_res.add_vline(x=0, line_color="white", line_dash="dash")
    fig_res.update_layout(
        template="plotly_dark",
        height=430,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,20,30,0.6)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=30, r=30, t=50, b=30)
    )
    st.plotly_chart(fig_res, use_container_width=True)

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Section 3: Regression Benchmark Table
st.markdown(render_section_header("table", tr("reg_comparison_header"), level="h3"), unsafe_allow_html=True)

benchmark_data = [
    {
        "Model": "Ridge Regression (L2, α=10.0)",
        "LOOCV MAE ($M)": "$194.99M",
        "Test MAE ($M)": "$497.70M",
        "Test RMSE ($M)": "$535.21M",
        "Test R²": "-0.2818",
        "Karakteristik / Feature Sparsity" if is_id() else "Characteristics / Feature Sparsity": (
            "Shrinkage L2, menangani multikolinearitas antar-fitur" if is_id()
            else "L2 Shrinkage, addresses collinearity across predictors"
        )
    },
    {
        "Model": "Lasso Regression (L1, α=20.0)",
        "LOOCV MAE ($M)": "$197.50M",
        "Test MAE ($M)": "$644.46M",
        "Test RMSE ($M)": "$704.78M",
        "Test R²": "-1.2226",
        "Karakteristik / Feature Sparsity" if is_id() else "Characteristics / Feature Sparsity": (
            "Sparsity: 7 fitur dieliminasi ke koefisien 0" if is_id()
            else "Sparsity: 7 redundant predictors zeroed out"
        )
    },
    {
        "Model": "Decision Tree Regressor (Depth=2)",
        "LOOCV MAE ($M)": "$279.90M",
        "Test MAE ($M)": "$425.40M",
        "Test RMSE ($M)": "$488.32M",
        "Test R²": "-0.0670",
        "Karakteristik / Feature Sparsity" if is_id() else "Characteristics / Feature Sparsity": (
            "Split non-linear berdasarkan runtime_minutes & budget" if is_id()
            else "Non-linear partitions on runtime & budget splits"
        )
    }
]
st.dataframe(pd.DataFrame(benchmark_data), use_container_width=True)

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Section 4: Detailed Test Set Prediction Table
st.markdown(render_section_header("table", tr("reg_table_header"), level="h3"), unsafe_allow_html=True)

test_reg_table = pd.DataFrame({
    "movie_title": df_test["movie_title"],
    "budget": df_test["production_budget_millions"].apply(lambda x: f"${x:,.1f}M"),
    "actual_box_office": y_test_reg.apply(lambda x: f"${x:,.1f}M"),
    "predicted_box_office": [f"${p:,.1f}M" for p in y_pred_reg],
    "absolute_error": [f"${abs(act - pred):,.1f}M" for act, pred in zip(y_test_reg, y_pred_reg)],
    "error_percentage": [f"{(abs(act - pred) / act) * 100:.1f}%" for act, pred in zip(y_test_reg, y_pred_reg)]
})

st.dataframe(
    test_reg_table,
    use_container_width=True,
    column_config={
        "movie_title": "Judul Film" if is_id() else "Movie Title",
        "budget": "Anggaran ($M)" if is_id() else "Budget ($M)",
        "actual_box_office": "Box Office Aktual" if is_id() else "Actual Box Office",
        "predicted_box_office": "Box Office Prediksi" if is_id() else "Predicted Box Office",
        "absolute_error": "Selisih Error ($M)" if is_id() else "Absolute Error ($M)",
        "error_percentage": "Error (%)" if is_id() else "Error (%)"
    }
)

render_sidebar_footer()
