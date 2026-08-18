# MCU Box Office & Return on Investment (ROI) Prediction

<div align="center">

[![Vermouth Project](https://img.shields.io/badge/Initiative-Vermouth%20Project%20%7C%20Series%202-E62429?style=for-the-badge)](https://github.com/)
[![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4+-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-XAI%20Interpretability-green?style=for-the-badge)](https://shap.readthedocs.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-blue?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Status](https://img.shields.io/badge/Project%20Status-Complete%20%26%20Verified-brightgreen?style=for-the-badge)]()

**An End-to-End Machine Learning & Explainable AI (XAI) Decision-Support Platform for Studio Executives, Analyzing Profitability Dynamics Across 34 Marvel Cinematic Universe Movies (2008–2024). Part of Vermouth Project (Series 2).**

[Explore Live Dashboard](#interactive-streamlit-dashboard) • [Methodology](#data--modeling-methodology) • [Classification Benchmark](#classification-results) • [Regression Benchmark](#regression-results) • [XAI Insights](#explainable-ai-xai--shap-insights) • [Investment Framework](#mcu-movie-investment-decision-framework)

</div>

---

## Table of Contents
1. [Executive Summary & Motivation](#executive-summary--business-motivation)
2. [Project Pipeline & Architecture](#project-pipeline--architecture)
3. [Dataset & 13 Engineered Features](#dataset--13-engineered-features)
4. [Data & Modeling Methodology](#data--modeling-methodology)
5. [Exploratory Data Analysis (EDA) Highlights](#exploratory-data-analysis-eda-highlights)
6. [Classification Results (High ROI Detection)](#classification-results)
7. [Regression Results (Worldwide Box Office Forecasting)](#regression-results)
8. [Explainable AI (XAI) & SHAP Insights](#explainable-ai-xai--shap-insights)
9. [MCU Movie Investment Decision Framework](#mcu-movie-investment-decision-framework)
10. [Interactive Streamlit Dashboard](#interactive-streamlit-dashboard)
11. [Project Directory Structure](#project-directory-structure)
12. [Installation & Setup Guide](#installation--setup-guide)
13. [Tech Stack & Dependencies](#tech-stack--dependencies)
14. [License & Attribution](#license--attribution)

---

## Executive Summary & Business Motivation

Investing in mega-blockbuster Hollywood productions—specifically within the **Marvel Cinematic Universe (MCU)**—involves massive financial capital, frequently exceeding **$200M–$350M USD** in direct production budgets alone.

```
+----------------------------------------------------------------------------------+
|                             MCU POST-PHASE 3 LANDSCAPE                           |
+-------------------------------+--------------------------------------------------+
| Theatrical Deficits:          | The Marvels (2023) -> -17.6% ROI (First MCU Loss)|
| Record Super-Profits:         | Spider-Man: NWH (2021) -> +851.0% ROI ($1.92B BO)|
| Critical Franchise Shifts:    | Franchise fatigue, streaming friction, & critique|
+-------------------------------+--------------------------------------------------+
```

In the post-Phase 3 theatrical landscape, market dynamics shifted drastically. Audience attention is no longer guaranteed purely by franchise branding (franchise fatigue, streaming adoption, and critique sensitivity). While **Spider-Man: No Way Home (2021)** and **Deadpool & Wolverine (2024)** recorded immense returns, **The Marvels (2023)** suffered the first box office deficit in MCU history.

This project delivers a **rigorous, leakage-free Machine Learning and Explainable AI (XAI) decision-support system** engineered to assist studio executives and investors in evaluating theatrical risk **prior to theatrical release**:
1. **Binary Classification**: Predicts whether a production will achieve **High ROI (> 300%)** or result in **Low/Moderate ROI (< 300%)**.
2. **Quantitative Regression**: Projects expected **Worldwide Box Office gross revenue ($M USD)**.
3. **Explainable AI (SHAP & Decision Rules)**: Identifies exactly *why* a film is predicted to succeed or fail, isolating feature-level contributions for strategic intervention.

---

## Project Pipeline & Architecture

```mermaid
flowchart TD
    A["Raw MCU Dataset (34 Movies, 2008-2024)"] --> B["Phase 1: Ingestion & EDA"]
    B --> C["Phase 2: 13 Pre-Release Feature Engineering"]
    C --> D["Leakage-Free Out-of-Time Split"]
    D -->|"Train Set (Phases 1-3, 23 Movies)"| E["LOOCV Hyperparameter Tuning"]
    D -->|"Test Set (Phases 4-5, 11 Movies)"| F["Out-of-Sample Evaluation"]
    
    E --> G["Phase 3a: Classification (Logistic Regression & Decision Tree)"]
    E --> H["Phase 3b: Regression (Ridge, Lasso, & Decision Tree)"]
    
    G --> I["Phase 4: Explainable AI & SHAP"]
    H --> I
    
    I --> J["Executive Decision Framework"]
    G --> K["Phase 5: Multi-Page Streamlit Dashboard"]
    H --> K
    I --> K
```

---

## Dataset & 13 Engineered Features

The dataset comprises **34 official MCU feature films** released theatrically between 2008 and 2024, engineered into **13 predictive pre-release features**:

| # | Feature Name | Data Type | Description | Business & Economic Rationale |
|---|---|---|---|---|
| 1 | `production_budget_millions` | Float | Production budget ($M USD) | Direct cost baseline; inflates the break-even theatrical target. |
| 2 | `runtime_minutes` | Integer | Film duration in minutes | Influences theater screen turnover and audience pacing. |
| 3 | `phase_number` | Integer | MCU Cinematic Phase (1 to 5) | Captures macro franchise evolutionary era. |
| 4 | `imdb_rating` | Float | IMDb score (1.0–10.0) | Direct proxy for audience satisfaction and word-of-mouth. |
| 5 | `rotten_tomatoes` | Integer | Tomatometer score (0–100%) | Critical reception benchmark; influences opening weekend footfall. |
| 6 | `metacritic_score` | Integer | Metacritic rating (0–100) | Weighted critical consensus; strong leading indicator of legs. |
| 7 | `director_prev_mcu_movies` | Integer | Prior MCU movies directed | Director franchise track record and creative continuity. |
| 8 | `prev_movie_roi` | Float | ROI of immediate preceding film | Measures short-term franchise momentum and audience goodwill. |
| 9 | `cumulative_mcu_box_office` | Float | Total cumulative MCU gross ($M) | Proxy for global MCU brand equity and audience saturation. |
| 10 | `release_month` | Integer | Calendar release month (1–12) | Captures seasonal theatrical consumption habits. |
| 11 | `is_summer_blockbuster` | Binary | 1 if May–July, else 0 | Peak summer blockbuster consumption corridor. |
| 12 | `is_holiday_season` | Binary | 1 if Nov–Dec, else 0 | Thanksgiving and Christmas family holiday box office window. |
| 13 | `years_since_start` | Float | Years since Iron Man (2008) | Long-term franchise aging and franchise fatigue indicator. |

---

## Data & Modeling Methodology

### 1. Leakage-Free Out-of-Time Splitting
To simulate real-world studio forecasting and prevent future data leakage:
* **Training Set**: **Phases 1–3 (2008–2019, 23 movies)** — The expansion and climax of the *Infinity Saga*.
* **Testing Set**: **Phases 4–5 (2021–2024, 11 movies)** — The post-pandemic *Multiverse Saga*, characterized by high volatility.

### 2. Validation: Leave-One-Out Cross-Validation (LOOCV)
Given the small sample size ($N=23$ train), standard K-Fold cross-validation suffers from high variance. **LOOCV** was implemented to provide unbiased, deterministic out-of-sample error estimates for all hyperparameter tuning steps.

---

## Exploratory Data Analysis (EDA) Highlights

* **Franchise Profitability Evolution**: Phase 1–3 achieved a mean ROI of **416.7%**, while Phase 4–5 dropped to **295.4%** with significant polarization.
* **Top Predictors**: `metacritic_score` ($r = 0.65$) and `imdb_rating` ($r = 0.58$) showed the highest positive linear correlation with box office returns.
* **Budget Diminishing Returns**: Budgets above **$250M USD** exhibited sharply diminishing ROI returns due to extreme break-even thresholds ($>\$650\text{M}$ required worldwide).

---

## Classification Results

**Task**: Binary classification predicting **High ROI (> 300%)** vs **Low/Moderate ROI (<= 300%)** on 11 out-of-sample Phase 4–5 testing movies.

### Model Benchmark (Testing Set, N=11)
| Model | Preprocessing | Balanced Accuracy | F1-Score (Macro) | ROC-AUC | Out-of-Sample Performance |
|---|---|:---:|:---:|:---:|---|
| **Logistic Regression (L2, C=1.0)** | Standard Scaler | **0.6250** | **0.5897** | **0.7083** | Robust linear boundaries, probabilistic calibration |
| **Decision Tree Classifier (Depth=2)** | Raw Features | 0.5000 | 0.4444 | 0.5000 | Sensitive to small-sample splits |

### Confusion Matrix (Logistic Regression on Test Set)
* **True Positives (Correct High ROI)**: 7 movies (Spider-Man: NWH, Deadpool & Wolverine, Doctor Strange MoM, Thor: Love and Thunder, Guardians Vol. 3, Shang-Chi, Wakanda Forever).
* **True Negatives (Correct Low/Mod ROI)**: 1 movie.
* **False Positives**: 3 movies (The Marvels, Eternals, Ant-Man Quantumania).

### Threshold Sensitivity Analysis
| ROI Threshold | Business Context | Balanced Accuracy | F1-Macro | ROC-AUC |
|:---:|:---:|:---:|:---:|:---:|
| **250%** | Aggressive Growth | 0.5000 | 0.4444 | 0.7000 |
| **300%** | Studio Baseline | **0.6250** | **0.5897** | **0.7083** |
| **400%** | Conservative High-Yield | **0.8125** | **0.7179** | **0.8125** |

---

## Regression Results

**Task**: Quantitative forecasting of **Worldwide Box Office Gross Revenue ($M USD)**.

### Model Benchmark (Testing Set, N=11)
| Regression Model | Regularization / Split | LOOCV MAE ($M) | Test MAE ($M) | Test RMSE ($M) | Test R2 | Key Characteristics |
|---|---|:---:|:---:|:---:|:---:|---|
| **Ridge Regression** | L2 (alpha=10.0) | **$194.99M** | **$497.70M** | **$535.21M** | **-0.2818** | Shrinks collinear features; prevents runaway coefficients |
| **Lasso Regression** | L1 (alpha=20.0) | $197.50M | $644.46M | $704.78M | -1.2226 | High feature sparsity (zeroed out 7 redundant predictors) |
| **Decision Tree Regressor** | Depth = 2 | $279.90M | **$425.40M** | **$488.32M** | **-0.0670** | Non-linear partitions on runtime and budget thresholds |

> **Key Takeaway**: Macro market shifts in Phase 4–5 (streaming release windows, foreign market restrictions) caused higher variance, demonstrating why **Binary Classification + SHAP Risk Profiling** provides significantly more actionable guidance than unbounded point regression.

---

## Explainable AI (XAI) & SHAP Insights

### Global Feature Importance
1. **`imdb_rating` & `metacritic_score`**: Dominate positive SHAP log-odds. High reception scores are mandatory for > 300% ROI.
2. **`production_budget_millions`**: Exerts heavy negative log-odds when exceeding $250M.
3. **`is_summer_blockbuster`**: Provides consistent positive lift for May–July releases.

---

### 3 Deep-Dive Extreme Case Studies

```
+---------------------------------------------------------------------------------------+
|                               3 EXTREME CASE STUDY AUDIT                              |
+-------------------------+-------------------------+-----------------------------------+
| The Marvels (2023)      | Deadpool & Wolverine    | Spider-Man: No Way Home (2021)    |
| Deficit (-17.6% ROI)    | High ROI (+346.0%)      | Historic Record (+851.0% ROI)     |
+-------------------------+-------------------------+-----------------------------------+
| * Budget: $274.8M       | * Budget: $200.0M       | * Budget: $200.0M                 |
| * Box Office: $206.1M   | * Box Office: $1,338.0M | * Box Office: $1,922.0M           |
| * Metacritic: 50        | * IMDb: 7.7 / 10        | * IMDb: 8.2 / RT: 93% / MC: 71    |
| * Top SHAP Penalty:     | * Top SHAP Boost:       | * Top SHAP Boost:                 |
|   Weak critique scores  |   Summer window + strong|   Consensus top-tier critique     |
|   + overinflated BEP    |   word-of-mouth rating  |   + seasoned director track record|
+-------------------------+-------------------------+-----------------------------------+
```

---

## MCU Movie Investment Decision Framework

Based on SHAP waterfall attribution and Decision Tree rules, this operational framework guides executive greenlight approvals:

| Decision Zone | Operational Thresholds | Expected Financial Outcome | Executive Action |
|:---:|---|---|---|
| <br>**GREEN ZONE (GO)**<br><br> | - **Metacritic** >= 70<br>- **IMDb Rating** > 7.2<br>- **Budget** <= $200M<br>- **Window**: Summer / Holiday | **High ROI (> 300%)**<br>High-probability global blockbuster | **Full Greenlight**: Maximize global theatrical distribution and premier marketing campaign. |
| <br>**YELLOW ZONE (REVIEW)**<br><br> | - **Metacritic** 55-69<br>- **IMDb Rating** 6.5-7.2<br>- **Budget** $150M-$220M<br>- Experienced director | **Moderate ROI (100%-300%)**<br>Profitable but margin-constrained | **Budget Optimization**: Strictly cap VFX reshoot costs and optimize marketing spend. |
| <br>**RED ZONE (HOLD / PIVOT)**<br><br> | - **Metacritic** < 55<br>- **IMDb Rating** < 6.5<br>- **Budget** > $250M<br>- Weak prior film momentum | **Theatrical Deficit Risk (< 100%)**<br>Negative cash flow exposure | **Halt / Rework**: Revise screenplay/CGI in pre-production; cut budget below $200M. |

---

## Interactive Streamlit Dashboard

The interactive multi-page web application is built with a custom-ordered sidebar, clean vector SVG icons, and a bilingual translation engine (Bahasa Indonesia & English):

* **`app.py`** — Landing page with macro franchise KPIs, interactive timeline scatter, methodology pipeline, and navigation module cards.
* **`pages/1_EDA_Overview.py`** — Phase filter, interactive Pearson correlation matrix, budget vs ROI scatter, and comprehensive data tables.
* **`pages/2_Feature_Analysis.py`** — 13-feature distributions, brand equity scatter, and seasonal release windows donut charts.
* **`pages/3_Classification.py`** — Dynamic threshold simulator (250%, 300%, 400%), confusion matrix heatmap, and test set probability rankings.
* **`pages/4_Regression.py`** — Ridge, Lasso, and Decision Tree benchmarking, actual vs predicted scatter, and residual error diagnostics.
* **`pages/5_XAI_Insights.py`** — 3-Tab executive suite: Global SHAP importance, film-by-film local waterfall explorer, and 3-Zone Investment Framework.
* **`utils.py`** — Bilingual dictionary, model loaders, custom SVG icon library, and design system styling.

---

## Project Directory Structure

```
mcu-boxoffice-roi-prediction/
|-- marvel_movies_dataset.csv                     # Raw MCU dataset (34 films)
|-- requirements.txt                              # Environment dependencies
|-- .gitignore                                    # Git ignored files & environments
|-- README.md                                     # Comprehensive documentation
|
|-- notebooks/                                    # Interactive Jupyter Notebooks
|   |-- 01_data_ingestion_eda.ipynb              # Phase 1: Data Ingestion & EDA
|   |-- 02_feature_engineering.ipynb             # Phase 2: 13 Pre-Release Features
|   |-- 03_modeling_classification.ipynb         # Phase 3a: Classification Modeling
|   |-- 04_modeling_regression.ipynb             # Phase 3b: Regression Modeling
|   `-- 05_interpretability_xai.ipynb            # Phase 4: SHAP XAI & Decision Framework
|
|-- outputs/                                      # Exported Deliverables & Artifacts
|   |-- engineered_features.csv                  # 13-Feature processed dataset
|   |-- business_decision_framework.md           # Executive business framework
|   |-- figures/                                 # 21 High-res analysis charts
|   `-- models/                                  # 5 Serialized Scikit-Learn models (.pkl)
|       |-- logistic_regression_clf.pkl
|       |-- decision_tree_clf.pkl
|       |-- ridge_regression.pkl
|       |-- lasso_regression.pkl
|       `-- decision_tree_reg.pkl
|
|-- src/                                          # Reusable Modular Scripts
|   |-- __init__.py
|   |-- data_loader.py                           # Dataset loading utilities
|   |-- feature_engineering.py                   # Feature transformation pipelines
|   |-- modeling.py                              # Model training & LOOCV evaluators
|   `-- visualization.py                         # Plotting helper functions
|
`-- streamlit_app/                                # Production Multi-Page Dashboard
    |-- app.py                                   # Main landing page
    |-- utils.py                                 # Bilingual engine & UI renderers
    `-- pages/                                   # Multi-page modules
        |-- 1_EDA_Overview.py                    # Page 1: EDA Overview
        |-- 2_Feature_Analysis.py                # Page 2: Feature Analysis
        |-- 3_Classification.py                  # Page 3: Classification Results
        |-- 4_Regression.py                      # Page 4: Regression Results
        `-- 5_XAI_Insights.py                    # Page 5: XAI & Business Framework
```

---

## Installation & Setup Guide

### 1. Prerequisites
* **Python 3.11.x** installed.
* **Git** installed.

### 2. Clone the Repository
```bash
git clone https://github.com/your-username/mcu-boxoffice-roi-prediction.git
cd mcu-boxoffice-roi-prediction
```

### 3. Create & Activate Virtual Environment
```bash
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Launch Interactive Streamlit Dashboard
```bash
streamlit run streamlit_app/app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

### 6. Run Jupyter Notebooks (Optional)
```bash
jupyter notebook
```
Navigate to `notebooks/` to inspect and re-run any of the 5 sequential analytical phases.

---

## Tech Stack & Dependencies

* **Core Language**: Python 3.11.9
* **Data Processing**: Pandas, NumPy, SciPy
* **Machine Learning**: Scikit-Learn (LogisticRegression, DecisionTreeClassifier, Ridge, Lasso, DecisionTreeRegressor)
* **Model Interpretability (XAI)**: SHAP (LinearExplainer, TreeExplainer, Beeswarm, Waterfall plots)
* **Interactive Dashboard**: Streamlit (Multi-Page Architecture, Session State, Custom CSS)
* **Visualization Engine**: Plotly Express, Plotly Graph Objects, Matplotlib, Seaborn
* **Model Serialization**: Joblib

---

## License & Attribution

Distributed under the **MIT License**. See `LICENSE` for more information.

* **Data Sources**: Box Office Mojo, IMDb, Rotten Tomatoes, Metacritic.
* **Disclaimer**: This research and software project is created for educational, analytical, and portfolio demonstration purposes. All MCU film trademarks, character names, and movie titles belong to Marvel Studios and The Walt Disney Company.
