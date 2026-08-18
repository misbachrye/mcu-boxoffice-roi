import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap

# --- PATH RESOLUTION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")
DATA_PATH = os.path.join(BASE_DIR, "outputs", "engineered_features.csv")
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")

# 13 Engineered Predictor Features
FEATURES = [
    "production_budget_millions",
    "runtime_minutes",
    "phase_number",
    "imdb_rating",
    "rotten_tomatoes",
    "metacritic_score",
    "director_prev_mcu_movies",
    "prev_movie_roi",
    "cumulative_mcu_box_office",
    "release_month",
    "is_summer_blockbuster",
    "is_holiday_season",
    "years_since_start"
]

TARGET_CLASS = "high_roi"
TARGET_REG = "worldwide_box_office_millions"

# --- ENTERPRISE VECTOR SVG ICON LIBRARY ---
ICONS = {
    # Brand / Media
    "film": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#E62429" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="2" width="20" height="20" rx="2.18" ry="2.18"></rect><line x1="7" y1="2" x2="7" y2="22"></line><line x1="17" y1="2" x2="17" y2="22"></line><line x1="2" y1="12" x2="22" y2="12"></line><line x1="2" y1="7" x2="7" y2="7"></line><line x1="2" y1="17" x2="7" y2="17"></line><line x1="17" y1="17" x2="22" y2="17"></line><line x1="17" y1="7" x2="22" y2="7"></line></svg>',
    "dollar": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#00E676" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"></line><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path></svg>',
    "trend_up": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FF9100" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"></polyline><polyline points="17 6 23 6 23 12"></polyline></svg>',
    "range": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#2979FF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"></path><line x1="4" y1="22" x2="4" y2="15"></line></svg>',
    
    # Analysis & AI
    "chart_bar": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#E62429" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>',
    "brain": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#D500F9" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96.44 2.5 2.5 0 0 1-2.96-3.08 3 3 0 0 1-.34-5.58 2.5 2.5 0 0 1 1.32-4.24 2.5 2.5 0 0 1 4.44-5.04z"></path><path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96.44 2.5 2.5 0 0 0 2.96-3.08 3 3 0 0 0 .34-5.58 2.5 2.5 0 0 0-1.32-4.24 2.5 2.5 0 0 0-4.44-5.04z"></path></svg>',
    "target": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#00E5FF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><circle cx="12" cy="12" r="6"></circle><circle cx="12" cy="12" r="2"></circle></svg>',
    "layers": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFD600" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"></polygon><polyline points="2 17 12 22 22 17"></polyline><polyline points="2 12 12 17 22 12"></polyline></svg>',
    "settings": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#76FF03" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"></circle><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"></path></svg>',
    
    # UI Elements
    "shield_check": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#00E676" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path><polyline points="9 12 11 14 15 10"></polyline></svg>',
    "fire": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FF3D00" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"></path></svg>',
    "filter": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E62429" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"></polygon></svg>',
    "table": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#90CAF9" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 3H5a2 2 0 0 0-2 2v4m6-6h10a2 2 0 0 1 2 2v4M9 3v18m0 0h10a2 2 0 0 0 2-2V9M9 21H5a2 2 0 0 1-2-2V9m0 0h18"></path></svg>',
    "compass": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFAB00" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"></polygon></svg>',
    "sparkles": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFD700" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z"></path></svg>',
    "pie_chart": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#AB47BC" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21.21 15.89A10 10 0 1 1 8 2.83"></path><path d="M22 12A10 10 0 0 0 12 2v10z"></path></svg>',
    "check_circle": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#00E676" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>',
    "alert_triangle": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FF1744" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>',
    "activity": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#00E5FF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline></svg>'
}

def render_section_header(icon_key, title_text, level="h3"):
    """
    Renders an accessible section title with an aligned vector SVG icon.
    """
    svg = ICONS.get(icon_key, "")
    if level == "h1":
        return f"""
            <div style="display:flex; align-items:center; gap:12px; margin-bottom:8px;">
                <div style="background:rgba(230,36,41,0.12); padding:8px; border-radius:10px; display:inline-flex;">
                    {svg}
                </div>
                <h1 style="margin:0; font-size:2.2rem; font-weight:800; color:#FFFFFF; letter-spacing:-0.5px;">{title_text}</h1>
            </div>
        """
    elif level == "h2":
        return f"""
            <div style="display:flex; align-items:center; gap:10px; margin-top:1.2rem; margin-bottom:8px;">
                <div style="background:rgba(255,255,255,0.06); padding:6px; border-radius:8px; display:inline-flex;">
                    {svg}
                </div>
                <h2 style="margin:0; font-size:1.4rem; font-weight:700; color:#FFFFFF;">{title_text}</h2>
            </div>
        """
    else:
        return f"""
            <div style="display:flex; align-items:center; gap:8px; margin-top:0.8rem; margin-bottom:8px;">
                <div style="display:inline-flex; align-items:center;">
                    {svg}
                </div>
                <span style="font-size:1.18rem; font-weight:700; color:#FFFFFF;">{title_text}</span>
            </div>
        """

# --- BILINGUAL DICTIONARY ---
TEXTS = {
    "id": {
        "lang_name": "Bahasa Indonesia",
        "app_title": "MARVEL CINEMATIC UNIVERSE",
        "app_subtitle": "Prediksi Box Office & Return on Investment (ROI) Berbasis Machine Learning & XAI",
        "stat_total_movies": "Total Film MCU (Fase 1–5)",
        "stat_total_bo": "Total Box Office Global",
        "stat_avg_roi": "Rata-Rata ROI Global",
        "stat_roi_range": "Rentang ROI (Min s/d Max)",
        "tab_overview": "Gambaran Proyek",
        "tab_pipeline": "Metodologi & Pipeline",
        "tab_guide": "Panduan Navigasi",
        "proj_motivation_title": "Motivasi Bisnis & Latar Belakang",
        "proj_motivation_body": """
Investasi produksi film skala *mega-blockbuster* di industri perfilman global, khususnya **Marvel Cinematic Universe (MCU)**, melibatkan komitmen modal yang sangat besar (berkisar antara **$200M hingga $350M USD** per judul film).

Pada era pasca-Fase 3, dinamika pasar mengalami pergeseran struktural (*franchise fatigue*, perubahan kebiasaan penonton pasca-pandemi, dan sensitivitas tinggi terhadap skor ulasan kritik). Film seperti **The Marvels (2023)** mencatatkan defisit box office perdana dalam sejarah MCU (-17.6% ROI), sedangkan **Spider-Man: No Way Home (2021)** dan **Deadpool & Wolverine (2024)** mencatatkan rekor keuntungan yang luar biasa.

Platform ini menyediakan sistem pendukung keputusan investasi studio berbasis Machine Learning terinterpretasi (**Explainable AI**) untuk:
1. **Klasifikasi Binary ROI**: Memprediksi apakah suatu film berpeluang menjadi *High ROI* (> 300%) atau *Low/Moderate ROI*.
2. **Estimasi Regresi Box Office**: Memproyeksikan total pendapatan global (*Worldwide Box Office*) sebelum film resmi tayang.
3. **Analisis Risiko Terinterpretasi (SHAP)**: Mengidentifikasi faktor-faktor pendorong dan penghambat performa finansial film.
""",
        "timeline_chart_title": "Linimasa Pendapatan Box Office & Anggaran Produksi MCU (2008–2024)",
        "pipeline_title": "Arsitektur Pipeline Data & Machine Learning",
        "pipeline_left": """
**1. Pembagian Data Out-of-Time (Bebas Kebocoran Data / Leakage-Free)**
- **Data Training**: Fase 1–3 (2008–2019, 23 Film) — Era ekspansi dan puncak *Infinity Saga*.
- **Data Testing**: Fase 4–5 (2021–2024, 11 Film) — Era multiversal pasca-pandemi (*Multiverse Saga*).

**2. Rekayasa 13 Fitur Kunci Pra-Rilis**
- *Resepsi & Kualitas*: IMDb Rating, Rotten Tomatoes, Metacritic.
- *Spesifikasi Produksi*: Production Budget, Runtime Minutes.
- *Rekam Jejak Kreatif*: Jumlah film MCU sebelumnya yang disutradarai.
- *Momentum & Brand Equity*: ROI film pendahulu, akumulasi box office waralaba, linimasa tahun.
- *Jendela Musim Rilis*: Bulan rilis, Summer Blockbuster dummy, Holiday Season dummy.
""",
        "pipeline_right": """
**3. Validasi & Hyperparameter Tuning**
- **Leave-One-Out Cross-Validation (LOOCV)** pada data training berukuran kecil guna mencegah overfitting dan menjamin generalisasi model.

**4. Model Machine Learning Komparatif**
- **Klasifikasi**: Logistic Regression (L2) & Decision Tree Classifier.
- **Regresi**: Ridge Regression (L2), Lasso Regression (L1 - Seleksi Fitur), & Decision Tree Regressor.

**5. Explainable AI (XAI) & Keputusan Bisnis**
- Koefisien Terstandarisasi, SHAP Global (Beeswarm & Bar), SHAP Local Waterfall per film, dan Business Decision Framework (Zona Hijau, Kuning, Merah).
""",
        "guide_title": "Panduan Modul Interaktif",
        "guide_text": "Gunakan menu navigasi di sidebar sebelah kiri untuk menjelajahi modul interaktif:",
        "guide_p1_title": "1. EDA Overview",
        "guide_p1_desc": "Distribusi metrik, heatmap korelasi interaktif, scatter budget vs ROI, dan tabel data per fase.",
        "guide_p2_title": "2. Feature Analysis",
        "guide_p2_desc": "Analisis mendalam 13 fitur rekayasa, dinamika brand equity, serta perbandingan jendela musim rilis.",
        "guide_p3_title": "3. Classification Results",
        "guide_p3_desc": "Analisis probabilitas High ROI, confusion matrix interaktif, dan simulasi sensitivitas threshold (250%, 300%, 400%).",
        "guide_p4_title": "4. Regression Results",
        "guide_p4_desc": "Benchmark model Ridge, Lasso, dan Decision Tree, scatter actual vs predicted, dan analisis residual error per film.",
        "guide_p5_title": "5. XAI & Business Insights",
        "guide_p5_desc": "Interpretasi global SHAP, diagnostik waterfall lokal (The Marvels, Deadpool & Wolverine, Spider-Man NWH), dan Business Decision Framework.",
        "sidebar_about_title": "Tentang Proyek",
        "sidebar_about_body": """
- **Dataset**: 34 Film MCU (2008–2024)
- **Framework**: Streamlit & Plotly
- **Model Engine**: Scikit-Learn & SHAP
""",
        # EDA Page
        "eda_title": "Exploratory Data Analysis (EDA) Overview",
        "eda_subtitle": "Eksplorasi interaktif tren finansial, korelasi variabel, dan dinamika performa box office antar-fase sinematik MCU.",
        "filter_header": "Filter Data",
        "filter_phase_label": "Pilih Fase Sinematik MCU:",
        "filter_warning": "Silakan pilih minimal satu Fase MCU pada filter sidebar.",
        "eda_stat_header": "Ringkasan Metrik Kunci (Data Terfilter)",
        "eda_selected_count": "Jumlah Film Terpilih",
        "eda_avg_roi": "Rata-Rata ROI",
        "eda_max_bo": "Max Box Office",
        "eda_min_roi": "Min ROI",
        "eda_heatmap_header": "Heatmap Korelasi Pearson Interaktif",
        "eda_heatmap_desc": "Analisis hubungan linier antar-fitur kontinu terhadap target Worldwide Box Office dan ROI.",
        "eda_heatmap_title": "Matriks Korelasi Fitur Kunci MCU",
        "eda_scatter_box_header": "Dinamika Anggaran, ROI, & Perbandingan Antar-Fase",
        "eda_scatter_title": "Scatter Plot: Production Budget vs ROI Percentage",
        "eda_scatter_threshold": "Ambang High ROI (300%)",
        "eda_box_title": "Distribusi ROI per Fase Sinematik",
        "eda_table_header": "Data Lengkap Film MCU Terfilter",
        
        # Feature Analysis Page
        "fa_title": "Feature Engineering & Predictor Analysis",
        "fa_subtitle": "Analisis karakteristik 13 fitur rekayasa pra-rilis, dinamika brand equity, dan efek jendela rilis musiman.",
        "fa_table_header": "Tabel 13 Fitur Hasil Rekayasa Pra-Rilis",
        "fa_feature_dist_header": "Distribusi Fitur Interaktif",
        "fa_select_feature_label": "Pilih Fitur untuk Dianalisis:",
        "fa_brand_equity_header": "Dinamika Brand Equity MCU vs ROI Film",
        "fa_brand_equity_desc": "Menganalisis korelasi akumulasi pendapatan waralaba terhadap ROI film berikutnya.",
        "fa_brand_chart_title": "Akumulasi Box Office MCU ($M) vs Individual Movie ROI (%)",
        "fa_season_header": "Proporsi Jendela Musim Rilis",
        "fa_season_pie_title": "Distribusi Film Berdasarkan Musim Rilis",
        
        # Classification Page
        "clf_title": "Classification Modeling & High ROI Prediction",
        "clf_subtitle": "Evaluasi model klasifikasi biner (Logistic Regression & Decision Tree) dalam mendeteksi film High ROI (> 300%).",
        "clf_threshold_label": "Pilih Ambang Batas ROI (Threshold):",
        "clf_model_label": "Pilih Model Klasifikasi:",
        "clf_metrics_header": "Performa Model pada Testing Set (Fase 4–5, N=11)",
        "clf_cm_header": "Confusion Matrix Interaktif",
        "clf_cm_title": "Confusion Matrix (High ROI vs Low/Moderate ROI)",
        "clf_prob_chart_title": "Probabilitas High ROI Tiap Film Testing (Fase 4–5)",
        "clf_table_header": "Tabel Prediksi Film Testing (Fase 4–5)",
        "clf_sensitivity_header": "Analisis Sensitivitas Ambang Batas ROI (250% vs 300% vs 400%)",
        "clf_sensitivity_desc": "Perbandingan stabilitas metrik evaluasi pada berbagai skenario ambang profitabilitas studio.",
        "clf_sensitivity_title": "Sensitivitas Metrik Klasifikasi vs Ambang Batas ROI",

        # Regression Page
        "reg_title": "Regression Modeling & Box Office Forecasting",
        "reg_subtitle": "Evaluasi model regresi kuantitatif (Ridge, Lasso, Decision Tree) dalam memproyeksikan Worldwide Box Office.",
        "reg_select_model": "Pilih Model Regresi:",
        "reg_metrics_header": "Performa Model pada Testing Set (Fase 4–5, N=11)",
        "reg_scatter_header": "Scatter Plot: Aktual vs Prediksi Worldwide Box Office",
        "reg_scatter_title": "Actual vs Predicted Worldwide Box Office ($M)",
        "reg_residual_header": "Analisis Residual Error per Film (Fase 4–5)",
        "reg_residual_title": "Residual Error ($M): Prediksi - Aktual",
        "reg_comparison_header": "Tabel Perbandingan 3 Model Regresi",
        "reg_table_header": "Detail Prediksi Regresi 11 Film Testing (Fase 4–5)",

        # XAI Page
        "xai_title": "Explainable AI (XAI) & Business Insights",
        "xai_subtitle": "Interpretasi mendalam model Machine Learning menggunakan SHAP (Global & Local) dan framework keputusan investasi eksekutif studio.",
        "xai_global_header": "Interpretasi SHAP Global (Tingkat Makro)",
        "xai_cases_header": "Diagnostik SHAP Waterfall per Film (Tingkat Mikro)",
        "xai_framework_header": "Framework Pengambilan Keputusan Investasi Eksekutif Studio",
        "xai_tree_rules_header": "Ekstraksi Aturan Keputusan (Decision Rules)",
    },
    "en": {
        "lang_name": "English",
        "app_title": "MARVEL CINEMATIC UNIVERSE",
        "app_subtitle": "Machine Learning & XAI-Powered Box Office & ROI Prediction Platform",
        "stat_total_movies": "Total MCU Movies (Phases 1–5)",
        "stat_total_bo": "Total Worldwide Box Office",
        "stat_avg_roi": "Global Average ROI",
        "stat_roi_range": "ROI Range (Min to Max)",
        "tab_overview": "Project Overview",
        "tab_pipeline": "Methodology & Pipeline",
        "tab_guide": "Navigation Guide",
        "proj_motivation_title": "Business Motivation & Strategic Context",
        "proj_motivation_body": """
Investing in *mega-blockbuster* Hollywood productions, particularly within the **Marvel Cinematic Universe (MCU)**, demands immense capital allocation (consistently ranging between **$200M and $350M USD** in direct production budget alone).

In the post-Phase 3 theatrical landscape, market dynamics underwent significant structural shifts (*franchise fatigue*, streaming window competition, and heightened critique score sensitivity). Productions such as **The Marvels (2023)** suffered the first box office deficit in MCU history (-17.6% ROI), while **Spider-Man: No Way Home (2021)** and **Deadpool & Wolverine (2024)** achieved historic super-profits.

This platform delivers an **Explainable AI (XAI)** decision-support architecture engineered to:
1. **Binary ROI Classification**: Predict whether an upcoming title will achieve *High ROI* (> 300%) or *Low/Moderate ROI*.
2. **Quantitative Box Office Regression**: Forecast total global theatrical receipts (*Worldwide Box Office*) prior to theatrical rollout.
3. **Interpretable Risk Diagnostics (SHAP)**: Uncover the exact positive and negative drivers influencing financial returns.
""",
        "timeline_chart_title": "MCU Box Office Revenue & Production Budget Timeline (2008–2024)",
        "pipeline_title": "Data & Machine Learning Pipeline Architecture",
        "pipeline_left": """
**1. Out-of-Time Data Splitting (Leakage-Free Validation)**
- **Training Set**: Phases 1–3 (2008–2019, 23 Movies) — Growth & peak *Infinity Saga*.
- **Testing Set**: Phases 4–5 (2021–2024, 11 Movies) — Multiversal post-pandemic era (*Multiverse Saga*).

**2. 13 Pre-Release Engineered Features**
- *Quality & Critical Consensus*: IMDb Rating, Rotten Tomatoes, Metacritic.
- *Production Specifications*: Production Budget, Runtime Minutes.
- *Creative Continuity*: Director previous MCU titles directed.
- *Momentum & Brand Equity*: Prior movie ROI, cumulative franchise box office, timeline duration.
- *Seasonal Release Windows*: Release month, Summer Blockbuster dummy, Holiday Season dummy.
""",
        "pipeline_right": """
**3. Validation & Hyperparameter Optimization**
- **Leave-One-Out Cross-Validation (LOOCV)** on small sample training data to prevent overfitting and ensure robust generalization.

**4. Comparative Machine Learning Models**
- **Classification**: Logistic Regression (L2) & Decision Tree Classifier.
- **Regression**: Ridge Regression (L2), Lasso Regression (L1 - Feature Sparsity), & Decision Tree Regressor.

**5. Explainable AI (XAI) & Strategic Framework**
- Standardized Coefficients, Global SHAP (Beeswarm & Bar), Local SHAP Waterfall, and 3-Zone Investment Framework (Green, Yellow, Red).
""",
        "guide_title": "Interactive Modules Guide",
        "guide_text": "Use the left sidebar navigation menu to explore the interactive modules:",
        "guide_p1_title": "1. EDA Overview",
        "guide_p1_desc": "Metric distributions, interactive correlation heatmap, budget vs ROI scatter, and phase data tables.",
        "guide_p2_title": "2. Feature Analysis",
        "guide_p2_desc": "In-depth analysis of 13 engineered features, brand equity dynamics, and seasonal release windows.",
        "guide_p3_title": "3. Classification Results",
        "guide_p3_desc": "High ROI probability analysis, interactive confusion matrix, and threshold sensitivity simulations (250%, 300%, 400%).",
        "guide_p4_title": "4. Regression Results",
        "guide_p4_desc": "Ridge, Lasso, and Decision Tree model benchmark, actual vs predicted scatter, and residual analysis.",
        "guide_p5_title": "5. XAI & Business Insights",
        "guide_p5_desc": "Global SHAP importance, local case studies (The Marvels, Deadpool & Wolverine, Spider-Man NWH), and Business Decision Framework.",
        "sidebar_about_title": "About Project",
        "sidebar_about_body": """
- **Dataset**: 34 MCU Movies (2008–2024)
- **Framework**: Streamlit & Plotly
- **Model Engine**: Scikit-Learn & SHAP
""",
        # EDA Page
        "eda_title": "Exploratory Data Analysis (EDA) Overview",
        "eda_subtitle": "Interactive exploration of financial trends, feature correlations, and box office dynamics across MCU phases.",
        "filter_header": "Data Filter",
        "filter_phase_label": "Select MCU Cinematic Phases:",
        "filter_warning": "Please select at least one MCU Phase in the sidebar filter.",
        "eda_stat_header": "Key Metrics Summary (Filtered Data)",
        "eda_selected_count": "Selected Movies Count",
        "eda_avg_roi": "Average ROI",
        "eda_max_bo": "Max Box Office",
        "eda_min_roi": "Min ROI",
        "eda_heatmap_header": "Interactive Pearson Correlation Heatmap",
        "eda_heatmap_desc": "Analyze linear relationships between continuous predictors and Box Office / ROI targets.",
        "eda_heatmap_title": "MCU Key Predictor Correlation Matrix",
        "eda_scatter_box_header": "Budget Dynamics, ROI, & Inter-Phase Comparisons",
        "eda_scatter_title": "Scatter Plot: Production Budget vs ROI Percentage",
        "eda_scatter_threshold": "High ROI Threshold (300%)",
        "eda_box_title": "ROI Distribution Across Cinematic Phases",
        "eda_table_header": "Complete Filtered MCU Movie Dataset",
        
        # Feature Analysis Page
        "fa_title": "Feature Engineering & Predictor Analysis",
        "fa_subtitle": "Analysis of 13 engineered pre-release features, brand equity dynamics, and seasonal release windows.",
        "fa_table_header": "13 Pre-Release Engineered Features Dataset",
        "fa_feature_dist_header": "Interactive Feature Distribution",
        "fa_select_feature_label": "Select Feature to Inspect:",
        "fa_brand_equity_header": "MCU Brand Equity Dynamics vs Film ROI",
        "fa_brand_equity_desc": "Examine whether increasing franchise cumulative box office guarantees higher individual movie ROI.",
        "fa_brand_chart_title": "Cumulative MCU Box Office ($M) vs Individual Movie ROI (%)",
        "fa_season_header": "Seasonal Release Window Breakdown",
        "fa_season_pie_title": "Movie Distribution by Release Season",
        
        # Classification Page
        "clf_title": "Classification Modeling & High ROI Prediction",
        "clf_subtitle": "Benchmark binary classification models (Logistic Regression & Decision Tree) predicting High ROI (> 300%).",
        "clf_threshold_label": "Select ROI Threshold Benchmark:",
        "clf_model_label": "Select Classifier Model:",
        "clf_metrics_header": "Model Evaluation on Testing Set (Phases 4–5, N=11)",
        "clf_cm_header": "Interactive Confusion Matrix",
        "clf_cm_title": "Confusion Matrix (High ROI vs Low/Moderate ROI)",
        "clf_prob_chart_title": "High ROI Predicted Probabilities (Phases 4–5)",
        "clf_table_header": "Test Set Movies Prediction Table (Phases 4–5)",
        "clf_sensitivity_header": "Threshold Sensitivity Analysis (250% vs 300% vs 400%)",
        "clf_sensitivity_desc": "Compare classification metric stability across different studio profitability threshold benchmarks.",
        "clf_sensitivity_title": "Classification Metrics Sensitivity vs ROI Threshold",

        # Regression Page
        "reg_title": "Regression Modeling & Box Office Forecasting",
        "reg_subtitle": "Quantitative regression model benchmark (Ridge, Lasso, Decision Tree) predicting Worldwide Box Office.",
        "reg_select_model": "Select Regression Model:",
        "reg_metrics_header": "Test Set Model Performance (Phases 4–5, N=11)",
        "reg_scatter_header": "Scatter Plot: Actual vs Predicted Worldwide Box Office",
        "reg_scatter_title": "Actual vs Predicted Worldwide Box Office ($M)",
        "reg_residual_header": "Residual Error Analysis Film-by-Film (Phases 4–5)",
        "reg_residual_title": "Residual Error ($M): Predicted - Actual",
        "reg_comparison_header": "Regression Models Benchmark Summary",
        "reg_table_header": "Test Set Movies Regression Predictions (Phases 4–5)",

        # XAI Page
        "xai_title": "Explainable AI (XAI) & Business Insights",
        "xai_subtitle": "Deep ML model interpretability using SHAP (Global & Local) and decision framework for studio executives.",
        "xai_global_header": "Global SHAP Feature Importance (Macro Level)",
        "xai_cases_header": "Film-by-Film SHAP Waterfall Diagnostics (Micro Level)",
        "xai_framework_header": "Studio Executive Movie Investment Decision Framework",
        "xai_tree_rules_header": "Decision Tree Rules Extraction",
    }
}

def get_current_language():
    """
    Get or initialize selected language from session state.
    """
    if "lang" not in st.session_state:
        st.session_state["lang"] = "id"
    return st.session_state["lang"]

def is_id():
    """
    Returns True if current language is Indonesian, False if English.
    """
    return get_current_language() == "id"

def render_language_selector():
    """
    Renders clean language toggle and custom ordered page navigation in the sidebar.
    """
    if "lang" not in st.session_state:
        st.session_state["lang"] = "id"
        
    st.sidebar.markdown(f"""
        <div style="display:flex; align-items:center; gap:8px; margin-top:0.2rem; margin-bottom:6px;">
            {ICONS.get('compass', '')}
            <span style="font-weight:700; font-size:0.92rem; color:#E2E8F0;">Language / Bahasa</span>
        </div>
    """, unsafe_allow_html=True)
    
    options = ["id", "en"]
    current_lang = st.session_state["lang"]
    current_index = 0 if current_lang == "id" else 1

    def on_lang_change():
        st.session_state["lang"] = st.session_state["_global_lang_key"]

    selected_lang = st.sidebar.selectbox(
        label="Language Selector",
        options=options,
        index=current_index,
        key="_global_lang_key",
        on_change=on_lang_change,
        format_func=lambda x: "Bahasa Indonesia (ID)" if x == "id" else "English (US)",
        label_visibility="collapsed"
    )
    st.session_state["lang"] = selected_lang

    st.sidebar.markdown("---")
    
    # Custom Ordered Page Navigation
    st.sidebar.markdown(f"""
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:8px;">
            {ICONS.get('layers', '')}
            <span style="font-weight:700; font-size:0.92rem; color:#E2E8F0;">
                {"Navigasi Halaman" if is_id() else "Page Navigation"}
            </span>
        </div>
    """, unsafe_allow_html=True)

    st.sidebar.page_link("app.py", label="Beranda & Ringkasan" if is_id() else "Home & Overview")
    st.sidebar.page_link("pages/1_EDA_Overview.py", label="1. EDA Overview")
    st.sidebar.page_link("pages/2_Feature_Analysis.py", label="2. Feature Analysis")
    st.sidebar.page_link("pages/3_Classification.py", label="3. Classification")
    st.sidebar.page_link("pages/4_Regression.py", label="4. Regression")
    st.sidebar.page_link("pages/5_XAI_Insights.py", label="5. XAI & Insights")

    return selected_lang

def render_sidebar_footer():
    """
    Renders standardized footer with project & Vermouth Project info at the very bottom of sidebar.
    """
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"""
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:6px;">
            {ICONS.get('shield_check', '')}
            <span style="font-weight:700; font-size:0.92rem; color:#E0E0E0;">{tr('sidebar_about_title')}</span>
        </div>
    """, unsafe_allow_html=True)
    st.sidebar.markdown(tr("sidebar_about_body"))
    st.sidebar.markdown(f"""
        <div style="margin-top: 1.4rem; padding-top: 0.8rem; border-top: 1px solid rgba(255,255,255,0.08); text-align: center;">
            <div style="font-size: 0.72rem; font-weight: 800; color: #FF5252; letter-spacing: 1.4px; text-transform: uppercase;">
                VERMOUTH PROJECT &bull; SERIES 2
            </div>
            <div style="font-size: 0.7rem; color: #64748B; margin-top: 2px;">
                Marvel Cinematic Universe Analytics
            </div>
        </div>
    """, unsafe_allow_html=True)

def tr(key):
    """
    Translate text key based on active session language.
    """
    lang = get_current_language()
    return TEXTS.get(lang, TEXTS["id"]).get(key, key)

@st.cache_resource
def load_all_models():
    """
    Load all serialized classification and regression models.
    """
    models = {
        "lr_clf": joblib.load(os.path.join(MODELS_DIR, "logistic_regression_clf.pkl")),
        "dt_clf": joblib.load(os.path.join(MODELS_DIR, "decision_tree_clf.pkl")),
        "ridge_reg": joblib.load(os.path.join(MODELS_DIR, "ridge_regression.pkl")),
        "lasso_reg": joblib.load(os.path.join(MODELS_DIR, "lasso_regression.pkl")),
        "dt_reg": joblib.load(os.path.join(MODELS_DIR, "decision_tree_reg.pkl")),
    }
    return models

@st.cache_data
def load_engineered_data():
    """
    Load the engineered MCU dataset with all 13 features and targets.
    """
    df = pd.read_csv(DATA_PATH)
    if "release_date" in df.columns:
        df["release_date"] = pd.to_datetime(df["release_date"])
    return df

@st.cache_data
def get_data_splits():
    """
    Split the dataset into out-of-time train (Phases 1-3) and test (Phases 4-5).
    """
    df = load_engineered_data()
    df_train = df[df["phase_number"] <= 3].copy().reset_index(drop=True)
    df_test = df[df["phase_number"] >= 4].copy().reset_index(drop=True)
    
    X_train = df_train[FEATURES]
    X_test = df_test[FEATURES]
    y_train_clf = df_train[TARGET_CLASS]
    y_test_clf = df_test[TARGET_CLASS]
    y_train_reg = df_train[TARGET_REG]
    y_test_reg = df_test[TARGET_REG]
    
    return df, df_train, df_test, X_train, X_test, y_train_clf, y_test_clf, y_train_reg, y_test_reg

@st.cache_data
def calculate_shap_clf():
    """
    Compute SHAP values for classification test set.
    """
    models = load_all_models()
    _, _, _, X_train, X_test, _, _, _, _ = get_data_splits()
    
    lr_pipe = models["lr_clf"]
    lr_scaler = lr_pipe.named_steps["scaler"]
    lr_model = lr_pipe.named_steps["clf"]
    
    X_train_scaled = pd.DataFrame(lr_scaler.transform(X_train), columns=FEATURES)
    X_test_scaled = pd.DataFrame(lr_scaler.transform(X_test), columns=FEATURES)
    
    explainer = shap.LinearExplainer(lr_model, X_train_scaled)
    shap_values = explainer(X_test_scaled)
    
    return explainer, shap_values, X_test_scaled

@st.cache_data
def calculate_shap_reg():
    """
    Compute SHAP values for regression test set.
    """
    models = load_all_models()
    _, _, _, X_train, X_test, _, _, _, _ = get_data_splits()
    
    ridge_pipe = models["ridge_reg"]
    ridge_scaler = ridge_pipe.named_steps["scaler"]
    ridge_model = ridge_pipe.named_steps["reg"]
    
    X_train_scaled = pd.DataFrame(ridge_scaler.transform(X_train), columns=FEATURES)
    X_test_scaled = pd.DataFrame(ridge_scaler.transform(X_test), columns=FEATURES)
    
    explainer = shap.LinearExplainer(ridge_model, X_train_scaled)
    shap_values = explainer(X_test_scaled)
    
    return explainer, shap_values, X_test_scaled

def apply_custom_styles():
    """
    Inject comprehensive CSS design system for a premium studio-executive dashboard.
    """
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Outfit:wght@500;600;700;800;900&family=JetBrains+Mono:wght@400;500;700&display=swap');
        
        /* Base typography & page backgrounds */
        html, body, [class*="css"], .stApp {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #E2E8F0;
        }
        
        /* Section Card Wrapper */
        .section-box {
            background: linear-gradient(135deg, rgba(22, 24, 35, 0.85) 0%, rgba(15, 17, 26, 0.95) 100%);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px;
            padding: 1.4rem;
            margin-top: 1rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 6px 24px rgba(0, 0, 0, 0.25);
        }

        /* Native Streamlit Metric Cards Styling */
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(26, 29, 44, 0.9) 0%, rgba(16, 18, 28, 0.95) 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.09) !important;
            border-radius: 14px !important;
            padding: 18px 20px !important;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3) !important;
            transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
            position: relative;
            overflow: hidden;
        }
        [data-testid="stMetric"]::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, #E62429, #FF5252);
            opacity: 0.8;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-4px) !important;
            border-color: rgba(230, 36, 41, 0.45) !important;
            box-shadow: 0 10px 28px rgba(230, 36, 41, 0.2) !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.82rem !important;
            font-weight: 700 !important;
            color: #94A3B8 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.6px !important;
            margin-bottom: 4px !important;
        }
        [data-testid="stMetricValue"] {
            font-family: 'Outfit', sans-serif !important;
            font-size: 1.85rem !important;
            font-weight: 800 !important;
            color: #F8FAFC !important;
            letter-spacing: -0.5px !important;
        }
        
        /* Interactive Nav Module Cards */
        .module-nav-card {
            background: linear-gradient(135deg, rgba(24, 27, 40, 0.9) 0%, rgba(16, 18, 28, 0.9) 100%);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 1.15rem;
            margin-bottom: 0.9rem;
            display: flex;
            align-items: flex-start;
            gap: 15px;
            transition: all 0.25s ease;
            box-shadow: 0 4px 16px rgba(0,0,0,0.25);
        }
        .module-nav-card:hover {
            border-color: #E62429;
            background: linear-gradient(135deg, rgba(35, 38, 55, 0.95) 0%, rgba(22, 24, 38, 0.95) 100%);
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(230, 36, 41, 0.2);
        }
        .module-icon-box {
            background: rgba(230, 36, 41, 0.12);
            border: 1px solid rgba(230, 36, 41, 0.25);
            padding: 10px;
            border-radius: 10px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }

        /* Tabs Styling */
        button[data-baseweb="tab"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 0.95rem !important;
            font-weight: 600 !important;
            color: #94A3B8 !important;
            padding: 10px 20px !important;
            border-radius: 8px 8px 0 0 !important;
            transition: color 0.2s ease, background 0.2s ease !important;
        }
        button[data-baseweb="tab"]:hover {
            color: #FFFFFF !important;
            background: rgba(255, 255, 255, 0.04) !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #FFFFFF !important;
            font-weight: 700 !important;
            border-bottom: 3px solid #E62429 !important;
            background: rgba(230, 36, 41, 0.08) !important;
        }
        
        /* 3-Zone Investment Framework Cards */
        .zone-card-green {
            background: linear-gradient(145deg, rgba(0, 230, 118, 0.09) 0%, rgba(10, 25, 18, 0.9) 100%);
            border: 1px solid rgba(0, 230, 118, 0.35);
            border-left: 5px solid #00E676;
            border-radius: 14px;
            padding: 1.35rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 6px 20px rgba(0, 230, 118, 0.1);
            transition: transform 0.2s ease;
        }
        .zone-card-green:hover {
            transform: translateY(-2px);
            border-color: #00E676;
        }
        .zone-card-yellow {
            background: linear-gradient(145deg, rgba(255, 214, 0, 0.09) 0%, rgba(25, 23, 10, 0.9) 100%);
            border: 1px solid rgba(255, 214, 0, 0.35);
            border-left: 5px solid #FFD600;
            border-radius: 14px;
            padding: 1.35rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 6px 20px rgba(255, 214, 0, 0.1);
            transition: transform 0.2s ease;
        }
        .zone-card-yellow:hover {
            transform: translateY(-2px);
            border-color: #FFD600;
        }
        .zone-card-red {
            background: linear-gradient(145deg, rgba(255, 23, 68, 0.09) 0%, rgba(28, 12, 15, 0.9) 100%);
            border: 1px solid rgba(255, 23, 68, 0.35);
            border-left: 5px solid #FF1744;
            border-radius: 14px;
            padding: 1.35rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 6px 20px rgba(255, 23, 68, 0.1);
            transition: transform 0.2s ease;
        }
        .zone-card-red:hover {
            transform: translateY(-2px);
            border-color: #FF1744;
        }
        
        /* Badge Pill */
        .badge-pill {
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.5px;
            color: #FFFFFF;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.3);
        }

        /* Hide Default Auto-Generated Page Nav to enforce Exact Custom Ordering */
        [data-testid="stSidebarNav"], [data-testid="stSidebarNavItems"] {
            display: none !important;
        }

        /* Custom Page Links in Sidebar */
        [data-testid="stPageLink-NavLink"] {
            background: rgba(255, 255, 255, 0.03) !important;
            border: 1px solid rgba(255, 255, 255, 0.06) !important;
            border-radius: 8px !important;
            margin-bottom: 5px !important;
            padding: 7px 12px !important;
            transition: all 0.2s ease !important;
        }
        [data-testid="stPageLink-NavLink"]:hover {
            background: rgba(230, 36, 41, 0.12) !important;
            border-color: rgba(230, 36, 41, 0.45) !important;
            transform: translateX(4px) !important;
        }

        /* Custom Scrollbars */
        ::-webkit-scrollbar {
            width: 7px;
            height: 7px;
        }
        ::-webkit-scrollbar-track {
            background: #0E1017;
        }
        ::-webkit-scrollbar-thumb {
            background: #2D3748;
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: #E62429;
        }
        </style>
    """, unsafe_allow_html=True)
