import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Ensure streamlit_app directory is on path
if "__file__" in globals():
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
else:
    sys.path.append("streamlit_app")

from utils import (
    load_engineered_data,
    apply_custom_styles,
    render_language_selector,
    render_sidebar_footer,
    render_section_header,
    ICONS,
    tr,
    is_id
)

st.set_page_config(
    page_title="EDA Overview | MCU ROI Prediction",
    layout="wide"
)

apply_custom_styles()
render_language_selector()

# Title with Icon
st.markdown(render_section_header("chart_bar", tr("eda_title"), level="h1"), unsafe_allow_html=True)
st.markdown(f'<div class="sub-header" style="text-align:left; margin-bottom:1.5rem;">{tr("eda_subtitle")}</div>', unsafe_allow_html=True)

# Load Data
df = load_engineered_data()

# Sidebar Filter: Fase MCU
st.sidebar.markdown("---")
st.sidebar.markdown(f"""
    <div style="display:flex; align-items:center; gap:8px; margin-bottom:6px;">
        {ICONS.get('filter', '')}
        <span style="font-weight:700; font-size:0.95rem; color:#E0E0E0;">{tr('filter_header')}</span>
    </div>
""", unsafe_allow_html=True)

all_phases = sorted(df["phase_number"].unique())
selected_phases = st.sidebar.multiselect(
    tr("filter_phase_label"),
    options=all_phases,
    default=all_phases,
    format_func=lambda x: f"Fase {x}" if is_id() else f"Phase {x}"
)

if not selected_phases:
    st.warning(tr("filter_warning"))
    st.stop()

# Filter Data
filtered_df = df[df["phase_number"].isin(selected_phases)].copy()

# Row 1: Key Metric Cards using native st.metric
st.markdown(render_section_header("sparkles", tr("eda_stat_header"), level="h3"), unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)

total_movies = len(filtered_df)
avg_roi = filtered_df["roi_percentage"].mean() if total_movies > 0 else 0
max_bo_row = filtered_df.loc[filtered_df["worldwide_box_office_millions"].idxmax()] if total_movies > 0 else None
min_roi_row = filtered_df.loc[filtered_df["roi_percentage"].idxmin()] if total_movies > 0 else None

with m1:
    st.metric(
        label=tr("eda_selected_count"),
        value=f"{total_movies} {'Film' if is_id() else 'Movies'}"
    )

with m2:
    st.metric(
        label=tr("eda_avg_roi"),
        value=f"{avg_roi:.1f}%"
    )

with m3:
    max_bo_val = max_bo_row['worldwide_box_office_millions'] if max_bo_row is not None else 0
    max_bo_title = max_bo_row['movie_title'] if max_bo_row is not None else '-'
    st.metric(
        label=f"{tr('eda_max_bo')} ({max_bo_title[:12]}...)",
        value=f"${max_bo_val:,.1f}M"
    )

with m4:
    min_roi_val = min_roi_row['roi_percentage'] if min_roi_row is not None else 0
    min_roi_title = min_roi_row['movie_title'] if min_roi_row is not None else '-'
    st.metric(
        label=f"{tr('eda_min_roi')} ({min_roi_title[:12]}...)",
        value=f"{min_roi_val:.1f}%"
    )

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Row 2: Correlation Heatmap
st.markdown(render_section_header("target", tr("eda_heatmap_header"), level="h3"), unsafe_allow_html=True)
st.write(tr("eda_heatmap_desc"))

CORR_COLS = [
    "production_budget_millions",
    "worldwide_box_office_millions",
    "roi_percentage",
    "runtime_minutes",
    "imdb_rating",
    "rotten_tomatoes",
    "metacritic_score",
    "director_prev_mcu_movies",
    "prev_movie_roi",
    "cumulative_mcu_box_office"
]

corr_matrix = filtered_df[CORR_COLS].corr()

fig_corr = px.imshow(
    corr_matrix,
    text_auto=".2f",
    aspect="auto",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    labels=dict(color="Korelasi" if is_id() else "Correlation"),
    title=f"<b>{tr('eda_heatmap_title')}</b>"
)
fig_corr.update_layout(
    template="plotly_dark",
    height=540,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(18,20,30,0.6)",
    font=dict(family="Plus Jakarta Sans, sans-serif"),
    xaxis_tickangle=-35,
    margin=dict(l=40, r=40, t=50, b=40)
)
st.plotly_chart(fig_corr, use_container_width=True)

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Row 3: Scatter Budget vs ROI & Boxplot ROI per Phase
st.markdown(render_section_header("layers", tr("eda_scatter_box_header"), level="h3"), unsafe_allow_html=True)
col_scatter, col_box = st.columns(2)

with col_scatter:
    fig_scatter = px.scatter(
        filtered_df,
        x="production_budget_millions",
        y="roi_percentage",
        color="phase_number",
        size="worldwide_box_office_millions",
        hover_name="movie_title",
        hover_data={
            "worldwide_box_office_millions": ":$.1fM",
            "production_budget_millions": ":$.1fM",
            "roi_percentage": ":.1f%",
            "imdb_rating": ":.1f"
        },
        labels={
            "production_budget_millions": "Anggaran Produksi ($M)" if is_id() else "Production Budget ($M)",
            "roi_percentage": "Return on Investment / ROI (%)",
            "phase_number": "Fase" if is_id() else "Phase",
            "worldwide_box_office_millions": "Box Office ($M)"
        },
        title=f"<b>{tr('eda_scatter_title')}</b>",
        color_continuous_scale="Viridis"
    )
    # Add horizontal threshold line
    fig_scatter.add_hline(
        y=300,
        line_dash="dash",
        line_color="#E62429",
        annotation_text=tr("eda_scatter_threshold"),
        annotation_position="bottom right"
    )
    fig_scatter.update_layout(
        template="plotly_dark",
        height=450,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,20,30,0.6)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=30, r=30, t=50, b=30)
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_box:
    fig_box = px.box(
        filtered_df,
        x="phase_number",
        y="roi_percentage",
        color="phase_number",
        points="all",
        hover_name="movie_title",
        labels={
            "phase_number": "Fase MCU" if is_id() else "MCU Phase",
            "roi_percentage": "Persentase ROI (%)" if is_id() else "ROI Percentage (%)"
        },
        title=f"<b>{tr('eda_box_title')}</b>",
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    fig_box.update_layout(
        template="plotly_dark",
        height=450,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,20,30,0.6)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=30, r=30, t=50, b=30)
    )
    st.plotly_chart(fig_box, use_container_width=True)

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Row 4: Data Table
st.markdown(render_section_header("table", tr("eda_table_header"), level="h3"), unsafe_allow_html=True)

display_cols = [
    "movie_title",
    "phase_number",
    "release_date",
    "production_budget_millions",
    "worldwide_box_office_millions",
    "roi_percentage",
    "imdb_rating",
    "rotten_tomatoes",
    "metacritic_score"
]

format_dict = {
    "release_date": lambda x: x.strftime("%Y-%m-%d") if pd.notnull(x) else "-",
    "production_budget_millions": "${:,.1f}M",
    "worldwide_box_office_millions": "${:,.1f}M",
    "roi_percentage": "{:,.1f}%",
    "imdb_rating": "{:.1f}",
    "rotten_tomatoes": "{}%",
    "metacritic_score": "{}"
}

formatted_table = filtered_df[display_cols].copy()
for col, fmt in format_dict.items():
    if col in formatted_table.columns:
        if callable(fmt):
            formatted_table[col] = formatted_table[col].apply(fmt)
        else:
            formatted_table[col] = formatted_table[col].apply(lambda v: fmt.format(v) if pd.notnull(v) else "-")

st.dataframe(
    formatted_table,
    use_container_width=True,
    column_config={
        "movie_title": "Judul Film" if is_id() else "Movie Title",
        "phase_number": "Fase" if is_id() else "Phase",
        "release_date": "Tanggal Rilis" if is_id() else "Release Date",
        "production_budget_millions": "Anggaran ($M)" if is_id() else "Budget ($M)",
        "worldwide_box_office_millions": "Worldwide Box Office ($M)",
        "roi_percentage": "ROI (%)",
        "imdb_rating": "IMDb",
        "rotten_tomatoes": "Rotten Tomatoes",
        "metacritic_score": "Metacritic"
    }
)

render_sidebar_footer()
