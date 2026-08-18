import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import shap

# Ensure streamlit_app directory is on path
if "__file__" in globals():
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
else:
    sys.path.append("streamlit_app")

from utils import (
    load_all_models,
    get_data_splits,
    calculate_shap_clf,
    calculate_shap_reg,
    apply_custom_styles,
    render_language_selector,
    render_sidebar_footer,
    render_section_header,
    ICONS,
    tr,
    is_id,
    FEATURES,
    FIGURES_DIR
)

st.set_page_config(
    page_title="XAI & Business Insights | MCU ROI Prediction",
    layout="wide"
)

apply_custom_styles()
render_language_selector()

# Main Page Header with Icon
st.markdown(render_section_header("brain", tr("xai_title"), level="h1"), unsafe_allow_html=True)
st.markdown(f'<div class="sub-header" style="text-align:left; margin-bottom:1.5rem;">{tr("xai_subtitle")}</div>', unsafe_allow_html=True)

# Load Models, Splits, and SHAP Explainers
models = load_all_models()
df, df_train, df_test, X_train, X_test, _, _, _, _ = get_data_splits()
explainer_clf, shap_values_clf, X_test_scaled_clf = calculate_shap_clf()

# 3 Main Tabs: Macro Global, Micro Local Diagnostics, and Executive Decision Framework
tab_macro, tab_micro, tab_framework = st.tabs([
    "Global Impact (Makro)" if is_id() else "Global Feature Impact",
    "Film Diagnostics & Waterfall (Mikro)" if is_id() else "Film Waterfall Diagnostics",
    "Investment Decision Framework" if not is_id() else "Framework Keputusan Investasi"
])

# ==========================================
# TAB 1: GLOBAL FEATURE IMPACT (MAKRO)
# ==========================================
with tab_macro:
    st.markdown(render_section_header("activity", tr('xai_global_header'), level="h3"), unsafe_allow_html=True)
    st.write(
        "SHAP (*SHapley Additive exPlanations*) mengukur kontribusi marginal masing-masing fitur dalam mengubah log-odds prediksi model klasifikasi Logistic Regression terhadap ambang batas High ROI (> 300%)."
        if is_id() else
        "SHAP (*SHapley Additive exPlanations*) quantifies the marginal contribution of each predictor toward shifting model log-odds predicting High ROI (> 300%)."
    )
    
    col_beeswarm, col_bar = st.columns(2)
    
    with col_beeswarm:
        st.markdown(render_section_header("layers", 'SHAP Beeswarm Plot (Distribusi & Dampak Nilai Fitur)' if is_id() else 'SHAP Beeswarm Plot (Directional Impact & Value)', level="h3"), unsafe_allow_html=True)
        beeswarm_path = os.path.join(FIGURES_DIR, "shap_summary_clf_beeswarm.png")
        if os.path.exists(beeswarm_path):
            st.image(beeswarm_path, use_container_width=True)
        else:
            fig, ax = plt.subplots(figsize=(8, 6))
            shap.plots.beeswarm(shap_values_clf, show=False)
            st.pyplot(fig)
            plt.close()
            
    with col_bar:
        st.markdown(render_section_header("chart_bar", 'SHAP Mean Absolute Feature Importance' if is_id() else 'SHAP Mean Absolute Feature Importance', level="h3"), unsafe_allow_html=True)
        bar_path = os.path.join(FIGURES_DIR, "shap_summary_clf_bar.png")
        if os.path.exists(bar_path):
            st.image(bar_path, use_container_width=True)
        else:
            fig, ax = plt.subplots(figsize=(8, 6))
            shap.plots.bar(shap_values_clf, show=False)
            st.pyplot(fig)
            plt.close()
            
    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
    
    # Macro Insights Callout
    st.markdown(render_section_header("compass", 'Insight Strategis Makro' if is_id() else 'Strategic Macro Takeaways', level="h3"), unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info(
            "**1. Resepsi Penonton & Kritik Mendominasi**\n\n"
            "`imdb_rating` dan `metacritic_score` merupakan fitur pendorong terkuat untuk probabilitas High ROI. Film dengan skor kritik tinggi memiliki daya tahan *theatrical legs* yang jauh lebih panjang."
            if is_id() else
            "**1. Word-of-Mouth & Critical Consensus Dominate**\n\n"
            "`imdb_rating` and `metacritic_score` exert the largest positive SHAP magnitude. High critical scores provide sustained theatrical legs."
        )
    with c2:
        st.warning(
            "**2. Beban Anggaran Ekstrem (> $250M)**\n\n"
            "`production_budget_millions` memberikan penalti log-odds negatif ketika anggaran melampaui $250M USD karena titik impas (break-even point) yang melambung tinggi."
            if is_id() else
            "**2. Mega-Budget Penalty (> $250M)**\n\n"
            "`production_budget_millions` imparts heavy negative log-odds when exceeding $250M USD due to inflated break-even thresholds."
        )
    with c3:
        st.success(
            "**3. Keuntungan Musim Rilis Summer**\n\n"
            "`is_summer_blockbuster` (Mei–Juli) secara konsisten memberikan dorongan positif bagi volume penjualan tiket pembuka (*opening weekend footfall*)."
            if is_id() else
            "**3. Summer Window Premium**\n\n"
            "`is_summer_blockbuster` (May–July) provides consistent positive lift in opening weekend theatrical footfall."
        )

# ==========================================
# TAB 2: FILM DIAGNOSTICS & WATERFALL (MIKRO)
# ==========================================
with tab_micro:
    st.markdown(render_section_header("target", tr('xai_cases_header'), level="h3"), unsafe_allow_html=True)
    st.write(
        "Pilih film dari testing set Fase 4–5 untuk menganalisis kontribusi lokal masing-masing fitur dalam memprediksi probabilitas keberhasilan finansialnya."
        if is_id() else
        "Select an out-of-time test movie (Phases 4–5) to inspect local feature-level contributions driving its predicted outcome."
    )
    
    # Movie Selector with Quick Preset Buttons
    col_sel, col_quick = st.columns([1.5, 2])
    with col_sel:
        selected_movie = st.selectbox(
            "Pilih Judul Film:" if is_id() else "Select Movie Title:",
            options=df_test["movie_title"].tolist(),
            index=0
        )
        
    with col_quick:
        st.markdown(f"<div style='font-size:0.85rem; font-weight:700; color:#94A3B8; margin-bottom:4px;'>{'PRESET STUDI KASUS EKSTRIM:' if is_id() else 'EXTREME CASE STUDY PRESETS:'}</div>", unsafe_allow_html=True)
        q1, q2, q3 = st.columns(3)
        if q1.button("The Marvels", use_container_width=True):
            selected_movie = "The Marvels"
        if q2.button("Deadpool & Wolverine", use_container_width=True):
            selected_movie = "Deadpool & Wolverine"
        if q3.button("Spider-Man: No Way Home", use_container_width=True):
            selected_movie = "Spider-Man: No Way Home"
            
    # Fetch data for selected movie
    movie_row = df_test[df_test["movie_title"] == selected_movie].iloc[0]
    movie_idx = df_test[df_test["movie_title"] == selected_movie].index[0]
    
    # Determine movie financial status & color
    actual_roi = movie_row["roi_percentage"]
    budget = movie_row["production_budget_millions"]
    bo = movie_row["worldwide_box_office_millions"]
    imdb = movie_row["imdb_rating"]
    rt = movie_row["rotten_tomatoes"]
    mc = movie_row["metacritic_score"]
    phase = movie_row["phase_number"]
    
    if actual_roi < 0:
        status_label = "DEFISIT" if is_id() else "DEFICIT"
        status_color = "#FF1744"
        bg_card = "rgba(255, 23, 68, 0.1)"
        border_card = "rgba(255, 23, 68, 0.4)"
        status_icon = ICONS.get('alert_triangle', '')
    elif actual_roi > 300:
        status_label = "HIGH ROI (SUKSES)" if is_id() else "HIGH ROI (SUCCESS)"
        status_color = "#00E676"
        bg_card = "rgba(0, 230, 118, 0.1)"
        border_card = "rgba(0, 230, 118, 0.4)"
        status_icon = ICONS.get('check_circle', '')
    else:
        status_label = "MODERATE ROI"
        status_color = "#FFD600"
        bg_card = "rgba(255, 214, 0, 0.1)"
        border_card = "rgba(255, 214, 0, 0.4)"
        status_icon = ICONS.get('sparkles', '')
        
    # Top Movie Header Card
    st.markdown(f"""
        <div style="background:{bg_card}; border:1px solid {border_card}; border-radius:14px; padding:1.4rem; margin-top:0.8rem; margin-bottom:1.4rem; box-shadow: 0 6px 20px rgba(0,0,0,0.3);">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:14px;">
                <div style="font-size:1.4rem; font-weight:800; color:#FFFFFF; font-family:'Outfit', sans-serif;">{selected_movie} <span style="font-size:0.95rem; color:#94A3B8; font-weight:500;">({'Fase' if is_id() else 'Phase'} {int(phase)})</span></div>
                <div style="display:flex; align-items:center; gap:6px;">
                    {status_icon}
                    <span class="badge-pill" style="background:{status_color};">{status_label}: {actual_roi:.1f}% ROI</span>
                </div>
            </div>
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap:10px; text-align:center;">
                <div style="background:rgba(18, 20, 30, 0.85); padding:12px 10px; border-radius:10px; border:1px solid rgba(255,255,255,0.06);">
                    <div style="color:#94A3B8; font-size:0.75rem; font-weight:700; text-transform:uppercase;">{'Anggaran' if is_id() else 'Budget'}</div>
                    <div style="font-weight:800; color:#FFF; font-size:1.25rem; font-family:'Outfit', sans-serif; margin-top:3px;">${budget:,.1f}M</div>
                </div>
                <div style="background:rgba(18, 20, 30, 0.85); padding:12px 10px; border-radius:10px; border:1px solid rgba(255,255,255,0.06);">
                    <div style="color:#94A3B8; font-size:0.75rem; font-weight:700; text-transform:uppercase;">{'Box Office' if is_id() else 'Box Office'}</div>
                    <div style="font-weight:800; color:#FFF; font-size:1.25rem; font-family:'Outfit', sans-serif; margin-top:3px;">${bo:,.1f}M</div>
                </div>
                <div style="background:rgba(18, 20, 30, 0.85); padding:12px 10px; border-radius:10px; border:1px solid rgba(255,255,255,0.06);">
                    <div style="color:#94A3B8; font-size:0.75rem; font-weight:700; text-transform:uppercase;">IMDb Rating</div>
                    <div style="font-weight:800; color:{status_color}; font-size:1.25rem; font-family:'Outfit', sans-serif; margin-top:3px;">{imdb:.1f} / 10</div>
                </div>
                <div style="background:rgba(18, 20, 30, 0.85); padding:12px 10px; border-radius:10px; border:1px solid rgba(255,255,255,0.06);">
                    <div style="color:#94A3B8; font-size:0.75rem; font-weight:700; text-transform:uppercase;">Metacritic</div>
                    <div style="font-weight:800; color:{status_color}; font-size:1.25rem; font-family:'Outfit', sans-serif; margin-top:3px;">{int(mc)} / 100</div>
                </div>
                <div style="background:rgba(18, 20, 30, 0.85); padding:12px 10px; border-radius:10px; border:1px solid rgba(255,255,255,0.06);">
                    <div style="color:#94A3B8; font-size:0.75rem; font-weight:700; text-transform:uppercase;">Rotten Tomatoes</div>
                    <div style="font-weight:800; color:{status_color}; font-size:1.25rem; font-family:'Outfit', sans-serif; margin-top:3px;">{int(rt)}%</div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # 2-Column Body: Waterfall Plot (Left) & Diagnostic Notes (Right)
    wf_col1, wf_col2 = st.columns([1.3, 1])
    
    with wf_col1:
        st.markdown(render_section_header("activity", 'SHAP Waterfall Plot (Kontribusi Fitur Film Ini)' if is_id() else 'SHAP Waterfall Plot (Feature Log-Odds Attribution)', level="h3"), unsafe_allow_html=True)
        fig_wf, ax_wf = plt.subplots(figsize=(8.5, 4.8))
        shap.plots.waterfall(shap_values_clf[movie_idx], show=False)
        plt.title(f"SHAP Waterfall — {selected_movie}", fontsize=11, fontweight="bold", pad=12)
        plt.tight_layout()
        st.pyplot(fig_wf)
        plt.close()
        
    with wf_col2:
        st.markdown(render_section_header("shield_check", 'Ringkasan Diagnosis Model' if is_id() else 'Model Diagnostic Summary', level="h3"), unsafe_allow_html=True)
        if actual_roi < 0:
            st.markdown(f"""
                <div class="zone-card-red" style="margin-top:0;">
                    <div style="font-size:1.05rem; font-weight:800; color:#FF1744; margin-bottom:8px; display:flex; align-items:center; gap:8px;">
                        {ICONS.get('alert_triangle', '')} {'DIAGNOSIS: DEFISIT BOX OFFICE' if is_id() else 'DIAGNOSIS: THEATRICAL DEFICIT'}
                    </div>
                    <ul style="color:#E2E8F0; font-size:0.88rem; line-height:1.6; margin-left:-12px;">
                        <li><b>{'Skor Ulasan Menekan Log-Odds:' if is_id() else 'Critique Penalties:'}</b> {'Rating Metacritic & IMDb di bawah standar aman mengurangi probabilitas model secara signifikan.' if is_id() else 'Metacritic and IMDb scores fell below franchise safety thresholds, driving model predictions toward Low ROI.'}</li>
                        <li><b>{'Beban Titik Impas (BEP) Masif:' if is_id() else 'Overinflated BEP:'}</b> {'Anggaran $' + f'{budget:,.1f}M menuntut pendapatan minimal $' + f'{(budget * 2.5):,.1f}M untuk balik modal.' if is_id() else 'A $' + f'{budget:,.1f}M production budget demanded over $' + f'{(budget * 2.5):,.1f}M in worldwide receipts.'}</li>
                        <li><b>{'Momentum Penonton Melemah:' if is_id() else 'Fatigue Dilution:'}</b> {'Sentimen waralaba pasca-Fase 4 tidak mampu menutupi kekurangan ulasan penonton.' if is_id() else 'Post-Phase 4 audience fatigue prevented the brand equity from overcoming lukewarm reception.'}</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
        elif actual_roi > 300:
            st.markdown(f"""
                <div class="zone-card-green" style="margin-top:0;">
                    <div style="font-size:1.05rem; font-weight:800; color:#00E676; margin-bottom:8px; display:flex; align-items:center; gap:8px;">
                        {ICONS.get('check_circle', '')} {'DIAGNOSIS: SUPER-PROFIT / HIGH ROI' if is_id() else 'DIAGNOSIS: HIGH ROI SUPER-PROFIT'}
                    </div>
                    <ul style="color:#E2E8F0; font-size:0.88rem; line-height:1.6; margin-left:-12px;">
                        <li><b>{'Resepsi Penonton Luar Biasa:' if is_id() else 'Exceptional Reception:'}</b> {'Skor ulasan tinggi menjadi katalis utama pendorong probabilitas keberhasilan model.' if is_id() else 'High audience ratings and critical consensus served as the primary upward drivers.'}</li>
                        <li><b>{'Efisiensi Modal Produksi:' if is_id() else 'Capital Efficiency:'}</b> {'Rasio pendapatan terhadap anggaran menghasilkan multiplier profitabilitas optimal.' if is_id() else 'Optimal gross-to-budget ratio produced outstanding return multiples.'}</li>
                        <li><b>{'Jendela Rilis & Word-of-Mouth:' if is_id() else 'Release Timing & Synergy:'}</b> {'Penjadwalan rilis strategis memaksimalkan potensi box office global.' if is_id() else 'Strategic release window maximized theatrical attendance.'}</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="zone-card-yellow" style="margin-top:0;">
                    <div style="font-size:1.05rem; font-weight:800; color:#FFD600; margin-bottom:8px; display:flex; align-items:center; gap:8px;">
                        {ICONS.get('sparkles', '')} {'DIAGNOSIS: MODERATE PROFITABILITY' if is_id() else 'DIAGNOSIS: MODERATE PROFITABILITY'}
                    </div>
                    <ul style="color:#E2E8F0; font-size:0.88rem; line-height:1.6; margin-left:-12px;">
                        <li><b>{'Profitabilitas Terbatas:' if is_id() else 'Constrained Margin:'}</b> {'Film mencatatkan keuntungan namun belum melampaui target ambang batas 300% ROI.' if is_id() else 'The title remained profitable but fell short of the 300% High ROI threshold.'}</li>
                        <li><b>{'Sensitivitas Resepsi:' if is_id() else 'Critique Sensitivity:'}</b> {'Skor kritik rata-rata membatasi momentum penayangan jangka panjang.' if is_id() else 'Average critique scores capped long-term theatrical legs.'}</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)

# ==========================================
# TAB 3: EXECUTIVE DECISION FRAMEWORK
# ==========================================
with tab_framework:
    st.markdown(render_section_header("shield_check", tr('xai_framework_header'), level="h3"), unsafe_allow_html=True)
    st.write(
        "Pedoman operasional bagi eksekutif studio Marvel/Disney untuk menyetujui anggaran (*greenlight approval*), mengoptimalkan biaya, atau menahan produksi sebelum rilis bioskop."
        if is_id() else
        "Operational framework designed for studio executives to greenlight production, optimize budgets, or pause projects prior to theatrical commitment."
    )
    
    col_g, col_y, col_r = st.columns(3)
    
    with col_g:
        st.markdown(f"""
            <div class="zone-card-green">
                <div style="font-size:1.15rem; font-weight:800; color:#00E676; margin-bottom:6px; display:flex; align-items:center; gap:8px;">
                    {ICONS.get('check_circle', '')} {'ZONA HIJAU (GO / GREENLIGHT)' if is_id() else 'GREEN ZONE (GO / GREENLIGHT)'}
                </div>
                <p style="font-size:0.85rem; color:#94A3B8; margin-bottom:10px;">
                    {'Probabilitas High ROI (> 300%) Sangat Tinggi' if is_id() else 'High Probability of High ROI (> 300%)'}
                </p>
                <ul style="color:#E2E8F0; font-size:0.85rem; line-height:1.55; margin-left:-12px;">
                    <li><b>Metacritic:</b> &ge; 70</li>
                    <li><b>IMDb Rating:</b> &gt; 7.2</li>
                    <li><b>Budget:</b> &le; $200M USD</li>
                    <li><b>Window:</b> Summer (Mei-Jul) / Holiday</li>
                </ul>
                <div style="background:rgba(0,230,118,0.18); border:1px solid rgba(0,230,118,0.3); padding:8px; border-radius:8px; font-size:0.82rem; color:#00E676; font-weight:800; margin-top:10px;">
                    {'AKSI: Full Greenlight & Maksimalkan Distribusi Global' if is_id() else 'ACTION: Full Greenlight & Premier Global Campaign'}
                </div>
            </div>
        """, unsafe_allow_html=True)
        
    with col_y:
        st.markdown(f"""
            <div class="zone-card-yellow">
                <div style="font-size:1.15rem; font-weight:800; color:#FFD600; margin-bottom:6px; display:flex; align-items:center; gap:8px;">
                    {ICONS.get('sparkles', '')} {'ZONA KUNING (REVIEW / OPTIMASI)' if is_id() else 'YELLOW ZONE (REVIEW / OPTIMIZE)'}
                </div>
                <p style="font-size:0.85rem; color:#94A3B8; margin-bottom:10px;">
                    {'Estimasi ROI Moderat (100% – 300%)' if is_id() else 'Moderate ROI Expected (100% – 300%)'}
                </p>
                <ul style="color:#E2E8F0; font-size:0.85rem; line-height:1.55; margin-left:-12px;">
                    <li><b>Metacritic:</b> 55 – 69</li>
                    <li><b>IMDb Rating:</b> 6.5 – 7.2</li>
                    <li><b>Budget:</b> $150M – $220M USD</li>
                    <li><b>Sutradara:</b> Berpengalaman MCU</li>
                </ul>
                <div style="background:rgba(255,214,0,0.18); border:1px solid rgba(255,214,0,0.3); padding:8px; border-radius:8px; font-size:0.82rem; color:#FFD600; font-weight:800; margin-top:10px;">
                    {'AKSI: Batasi Biaya Reshoot & Optimalkan Marketing' if is_id() else 'ACTION: Strictly Cap Reshoots & Target Marketing'}
                </div>
            </div>
        """, unsafe_allow_html=True)
        
    with col_r:
        st.markdown(f"""
            <div class="zone-card-red">
                <div style="font-size:1.15rem; font-weight:800; color:#FF1744; margin-bottom:6px; display:flex; align-items:center; gap:8px;">
                    {ICONS.get('alert_triangle', '')} {'ZONA MERAH (HOLD / PEROMBAKAN)' if is_id() else 'RED ZONE (HOLD / REWORK)'}
                </div>
                <p style="font-size:0.85rem; color:#94A3B8; margin-bottom:10px;">
                    {'Risiko Defisit / ROI Rendah (< 100%)' if is_id() else 'High Deficit Risk / Low ROI (< 100%)'}
                </p>
                <ul style="color:#E2E8F0; font-size:0.85rem; line-height:1.55; margin-left:-12px;">
                    <li><b>Metacritic:</b> &lt; 55</li>
                    <li><b>IMDb Rating:</b> &lt; 6.5</li>
                    <li><b>Budget:</b> &gt; $250M USD</li>
                    <li><b>Momentum:</b> ROI film sebelumnya negatif</li>
                </ul>
                <div style="background:rgba(255,23,68,0.18); border:1px solid rgba(255,23,68,0.3); padding:8px; border-radius:8px; font-size:0.82rem; color:#FF1744; font-weight:800; margin-top:10px;">
                    {'AKSI: Tahan Produksi / Pangkas Anggaran < $200M' if is_id() else 'ACTION: Halt & Revise Screenplay / Cap Budget < $200M'}
                </div>
            </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<div style='margin-top: 1.5rem;'></div>", unsafe_allow_html=True)
    
    # Decision Tree Rules Extraction Block
    st.markdown(render_section_header("settings", tr('xai_tree_rules_header'), level="h3"), unsafe_allow_html=True)
    st.code(
        """
[ATURAN POHON KEPUTUSAN (DECISION TREE CLASSIFICATION RULES)]
|--- IF runtime_minutes <= 127.50
|   |--- IF production_budget_millions <= 170.00
|   |   |--- PREDICTION: High ROI (> 300%) [Confidence: 85.7%]
|   |--- IF production_budget_millions > 170.00
|   |   |--- PREDICTION: Low/Moderate ROI [Confidence: 75.0%]
|--- IF runtime_minutes > 127.50
|   |--- IF metacritic_score <= 68.00
|   |   |--- PREDICTION: Low/Moderate ROI [Confidence: 66.7%]
|   |--- IF metacritic_score > 68.00
|   |   |--- PREDICTION: High ROI (> 300%) [Confidence: 90.0%]
        """,
        language="yaml"
    )

render_sidebar_footer()
