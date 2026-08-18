import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
    page_title="MCU Box Office & ROI Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_styles()

# Language selector in sidebar
render_language_selector()

# Load Data
df = load_engineered_data()

# Clean, Elegant Header
st.markdown(f"""
    <div style="text-align: center; margin-top: 0.2rem; margin-bottom: 1.8rem;">
        <div style="font-size: 0.78rem; font-weight: 700; color: #94A3B8; letter-spacing: 1.5px; text-transform: uppercase; margin-bottom: 5px;">
            VERMOUTH PROJECT &bull; SERIES 2
        </div>
        <h1 style="font-family: 'Outfit', sans-serif; font-size: 2.35rem; font-weight: 800; color: #FFFFFF; letter-spacing: 1px; margin: 0; text-transform: uppercase;">
            <span style="color: #E62429;">MARVEL</span> CINEMATIC UNIVERSE
        </h1>
        <div style="font-size: 1.02rem; color: #94A3B8; margin-top: 6px; font-weight: 500;">
            {tr("app_subtitle")}
        </div>
    </div>
""", unsafe_allow_html=True)

# Overview KPI Metrics using native Streamlit st.metric (clean, rock-solid across resolutions)
total_movies = len(df)
total_box_office = df["worldwide_box_office_millions"].sum()
avg_roi = df["roi_percentage"].mean()
min_roi = df["roi_percentage"].min()
max_roi = df["roi_percentage"].max()

col1, col2, col3, col4 = st.columns(4)

with col1:
    movie_label = f"{total_movies} Film" if is_id() else f"{total_movies} Movies"
    st.metric(
        label=tr("stat_total_movies"),
        value=movie_label,
        help="34 Film MCU resmi dari Iron Man (2008) hingga Deadpool & Wolverine (2024)" if is_id() else "34 Official MCU feature films from Iron Man (2008) to Deadpool & Wolverine (2024)"
    )

with col2:
    st.metric(
        label=tr("stat_total_bo"),
        value=f"${total_box_office/1000:.2f} B",
        help="Akumulasi pendapatan box office global seluruh 34 film MCU" if is_id() else "Cumulative worldwide box office across all 34 MCU movies"
    )

with col3:
    st.metric(
        label=tr("stat_avg_roi"),
        value=f"{avg_roi:.1f}%",
        help="Rata-rata persentase ROI ((Box Office - Budget) / Budget * 100)" if is_id() else "Average ROI percentage ((Box Office - Budget) / Budget * 100)"
    )

with col4:
    roi_range_str = f"{min_roi:.1f}% s/d {max_roi:.1f}%" if is_id() else f"{min_roi:.1f}% to {max_roi:.1f}%"
    st.metric(
        label=tr("stat_roi_range"),
        value=roi_range_str,
        help="The Marvels (-17.6%) s/d Spider-Man: No Way Home (851.0%)" if is_id() else "The Marvels (-17.6%) to Spider-Man: No Way Home (851.0%)"
    )

st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)

# Main Content: Tabs for Navigation Guide -> Pipeline -> Overview
tab_guide, tab_pipeline, tab_overview = st.tabs([
    tr("tab_guide"),
    tr("tab_pipeline"),
    tr("tab_overview")
])

with tab_guide:
    st.markdown(render_section_header("compass", tr("guide_title"), level="h3"), unsafe_allow_html=True)
    st.write(tr("guide_text"))
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
            <div class="module-nav-card">
                <div class="module-icon-box">{ICONS.get('chart_bar', '')}</div>
                <div>
                    <div style="font-weight:800; color:#FFFFFF; margin-bottom:4px; font-size:1.05rem;">{tr('guide_p1_title')}</div>
                    <div style="font-size:0.88rem; color:#94A3B8; line-height:1.55;">{tr('guide_p1_desc')}</div>
                </div>
            </div>
            <div class="module-nav-card">
                <div class="module-icon-box">{ICONS.get('settings', '')}</div>
                <div>
                    <div style="font-weight:800; color:#FFFFFF; margin-bottom:4px; font-size:1.05rem;">{tr('guide_p2_title')}</div>
                    <div style="font-size:0.88rem; color:#94A3B8; line-height:1.55;">{tr('guide_p2_desc')}</div>
                </div>
            </div>
            <div class="module-nav-card">
                <div class="module-icon-box">{ICONS.get('target', '')}</div>
                <div>
                    <div style="font-weight:800; color:#FFFFFF; margin-bottom:4px; font-size:1.05rem;">{tr('guide_p3_title')}</div>
                    <div style="font-size:0.88rem; color:#94A3B8; line-height:1.55;">{tr('guide_p3_desc')}</div>
                </div>
            </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
            <div class="module-nav-card">
                <div class="module-icon-box">{ICONS.get('trend_up', '')}</div>
                <div>
                    <div style="font-weight:800; color:#FFFFFF; margin-bottom:4px; font-size:1.05rem;">{tr('guide_p4_title')}</div>
                    <div style="font-size:0.88rem; color:#94A3B8; line-height:1.55;">{tr('guide_p4_desc')}</div>
                </div>
            </div>
            <div class="module-nav-card">
                <div class="module-icon-box">{ICONS.get('brain', '')}</div>
                <div>
                    <div style="font-weight:800; color:#FFFFFF; margin-bottom:4px; font-size:1.05rem;">{tr('guide_p5_title')}</div>
                    <div style="font-size:0.88rem; color:#94A3B8; line-height:1.55;">{tr('guide_p5_desc')}</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

with tab_pipeline:
    st.markdown(render_section_header("layers", tr("pipeline_title"), level="h3"), unsafe_allow_html=True)
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.info(tr("pipeline_left"))
    with col_b:
        st.success(tr("pipeline_right"))

with tab_overview:
    st.markdown(render_section_header("target", tr("proj_motivation_title"), level="h3"), unsafe_allow_html=True)
    st.write(tr("proj_motivation_body"))

    # Visual Summary: Box Office & ROI Trend over Time
    fig_trend = px.scatter(
        df,
        x="release_date",
        y="worldwide_box_office_millions",
        size="production_budget_millions",
        color="phase_number",
        hover_name="movie_title",
        hover_data={
            "roi_percentage": ":.1f%",
            "production_budget_millions": ":$.1fM",
            "phase_number": True
        },
        labels={
            "release_date": "Tanggal Rilis" if is_id() else "Release Date",
            "worldwide_box_office_millions": "Worldwide Box Office ($M)",
            "phase_number": "Fase MCU" if is_id() else "MCU Phase",
            "production_budget_millions": "Anggaran ($M)" if is_id() else "Budget ($M)"
        },
        title=f"<b>{tr('timeline_chart_title')}</b>",
        color_continuous_scale="Reds"
    )
    fig_trend.update_layout(
        template="plotly_dark",
        height=460,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,20,30,0.6)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    st.plotly_chart(fig_trend, use_container_width=True)

# Sidebar Footer
render_sidebar_footer()
