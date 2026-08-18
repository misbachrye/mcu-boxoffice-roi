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
    is_id,
    FEATURES
)

st.set_page_config(
    page_title="Feature Analysis | MCU ROI Prediction",
    layout="wide"
)

apply_custom_styles()
render_language_selector()

# Title with Icon
st.markdown(render_section_header("settings", tr("fa_title"), level="h1"), unsafe_allow_html=True)
st.markdown(f'<div class="sub-header" style="text-align:left; margin-bottom:1.5rem;">{tr("fa_subtitle")}</div>', unsafe_allow_html=True)

# Load Data
df = load_engineered_data()

# Section 1: 13 Features Table
st.markdown(render_section_header("table", tr("fa_table_header"), level="h3"), unsafe_allow_html=True)

display_feature_cols = ["movie_title"] + FEATURES
st.dataframe(
    df[display_feature_cols],
    use_container_width=True,
    column_config={
        "movie_title": "Judul Film" if is_id() else "Movie Title",
        "phase_number": "Fase" if is_id() else "Phase",
        "production_budget_millions": "Anggaran ($M)" if is_id() else "Budget ($M)",
        "runtime_minutes": "Durasi (Menit)" if is_id() else "Runtime (Min)",
        "imdb_rating": "IMDb",
        "rotten_tomatoes": "RT Score (%)",
        "metacritic_score": "Metacritic",
        "director_prev_mcu_movies": "Film MCU Sutradara Sebelumnya" if is_id() else "Director Prev MCU",
        "prev_movie_roi": "ROI Film Sebelumnya (%)" if is_id() else "Prev Movie ROI (%)",
        "cumulative_mcu_box_office": "Akumulasi BO ($M)" if is_id() else "Cumul BO ($M)",
        "release_month": "Bulan" if is_id() else "Month",
        "is_summer_blockbuster": "Summer Dummy",
        "is_holiday_season": "Holiday Dummy",
        "years_since_start": "Tahun" if is_id() else "Years"
    }
)

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Section 2: Interactive Feature Distribution
st.markdown(render_section_header("chart_bar", tr("fa_feature_dist_header"), level="h3"), unsafe_allow_html=True)

selected_feature = st.selectbox(
    tr("fa_select_feature_label"),
    options=FEATURES,
    index=0,
    format_func=lambda x: x.replace("_", " ").title()
)

col_bar, col_hist = st.columns(2)

with col_bar:
    fig_bar = px.bar(
        df,
        x="movie_title",
        y=selected_feature,
        color="phase_number",
        hover_name="movie_title",
        labels={
            "movie_title": "Judul Film" if is_id() else "Movie Title",
            selected_feature: selected_feature.replace("_", " ").title(),
            "phase_number": "Fase" if is_id() else "Phase"
        },
        title=f"<b>{selected_feature.replace('_', ' ').title()} Film-by-Film</b>",
        color_continuous_scale="Viridis"
    )
    fig_bar.update_layout(
        template="plotly_dark",
        height=430,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,20,30,0.6)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        xaxis_tickangle=-45,
        margin=dict(l=30, r=30, t=50, b=80)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with col_hist:
    fig_hist = px.histogram(
        df,
        x=selected_feature,
        color="phase_number",
        nbins=12,
        marginal="box",
        labels={
            selected_feature: selected_feature.replace("_", " ").title(),
            "phase_number": "Fase" if is_id() else "Phase"
        },
        title=f"<b>{'Distribusi & Boxplot:' if is_id() else 'Distribution & Boxplot:'} {selected_feature.replace('_', ' ').title()}</b>",
        color_discrete_sequence=px.colors.qualitative.Vivid
    )
    fig_hist.update_layout(
        template="plotly_dark",
        height=430,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,20,30,0.6)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=30, r=30, t=50, b=30)
    )
    st.plotly_chart(fig_hist, use_container_width=True)

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Section 3 & 4: Brand Equity Dynamics & Release Season Breakdown
col_brand, col_season = st.columns(2)

with col_brand:
    st.markdown(render_section_header("fire", tr("fa_brand_equity_header"), level="h3"), unsafe_allow_html=True)
    st.write(tr("fa_brand_equity_desc"))

    fig_brand = px.scatter(
        df,
        x="cumulative_mcu_box_office",
        y="roi_percentage",
        color="phase_number",
        size="worldwide_box_office_millions",
        hover_name="movie_title",
        hover_data={"production_budget_millions": ":$.1fM", "roi_percentage": ":.1f%"},
        labels={
            "cumulative_mcu_box_office": "Akumulasi Box Office MCU ($M)" if is_id() else "Cumulative Franchise Box Office ($M)",
            "roi_percentage": "ROI Film Individual (%)" if is_id() else "Individual Movie ROI (%)",
            "phase_number": "Fase" if is_id() else "Phase",
            "worldwide_box_office_millions": "Box Office ($M)"
        },
        title=f"<b>{tr('fa_brand_chart_title')}</b>",
        color_continuous_scale="Plasma"
    )
    fig_brand.add_hline(y=300, line_dash="dash", line_color="#E62429", annotation_text="High ROI (300%)")
    fig_brand.update_layout(
        template="plotly_dark",
        height=440,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,20,30,0.6)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=30, r=30, t=50, b=30)
    )
    st.plotly_chart(fig_brand, use_container_width=True)

with col_season:
    st.markdown(render_section_header("pie_chart", tr("fa_season_header"), level="h3"), unsafe_allow_html=True)
    
    # Calculate release categories
    def get_season(row):
        if row["is_summer_blockbuster"] == 1:
            return "Summer Blockbuster (Mei-Jul)" if is_id() else "Summer Blockbuster (May-Jul)"
        elif row["is_holiday_season"] == 1:
            return "Musim Liburan (Nov-Des)" if is_id() else "Holiday Season (Nov-Dec)"
        else:
            return "Jendela Reguler" if is_id() else "Regular Window"

    df["season_category"] = df.apply(get_season, axis=1)
    season_counts = df["season_category"].value_counts().reset_index()
    season_counts.columns = ["Season", "Count"]

    fig_pie = px.pie(
        season_counts,
        names="Season",
        values="Count",
        hole=0.45,
        title=f"<b>{tr('fa_season_pie_title')}</b>",
        color_discrete_sequence=["#FF5252", "#00E5FF", "#76FF03"]
    )
    fig_pie.update_layout(
        template="plotly_dark",
        height=440,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=30, r=30, t=50, b=30)
    )
    st.plotly_chart(fig_pie, use_container_width=True)

render_sidebar_footer()
