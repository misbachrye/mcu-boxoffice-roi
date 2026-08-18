"""
Feature Engineering Module
Constructs franchise momentum, director track record, seasonal, and interaction features
with strict guards against lookahead bias and target data leakage.
"""

from typing import List, Tuple
import pandas as pd
import numpy as np


def add_director_track_record(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the cumulative count of previous MCU movies directed by the same director(s)
    prior to each movie's release (ordered by mcu_timeline_order).
    """
    df = df.copy()
    counts = []
    director_history = {}
    
    for _, row in df.iterrows():
        director = row['director']
        prev_count = director_history.get(director, 0)
        counts.append(prev_count)
        director_history[director] = prev_count + 1
        
    df['director_prev_mcu_movies'] = counts
    return df


def add_franchise_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate prior franchise momentum indicators:
    - prev_movie_roi: ROI of the immediately preceding MCU release.
    - cumulative_mcu_box_office: Cumulative worldwide gross of all prior MCU movies.
    - prev_movie_box_office: Worldwide gross of the immediately preceding MCU release.
    """
    df = df.copy()
    
    # Preceding movie ROI (Iron Man gets 0.0 or 0 as baseline)
    df['prev_movie_roi'] = df['roi_percentage'].shift(1).fillna(0.0)
    
    # Preceding movie Box Office
    df['prev_movie_box_office'] = df['worldwide_box_office_millions'].shift(1).fillna(0.0)
    
    # Cumulative MCU Box Office prior to this movie
    df['cumulative_mcu_box_office'] = df['worldwide_box_office_millions'].cumsum().shift(1).fillna(0.0)
    
    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract calendar month, quarter, seasonality flags, and franchise maturity index.
    """
    df = df.copy()
    if not np.issubdtype(df['release_date'].dtype, np.datetime64):
        df['release_date'] = pd.to_datetime(df['release_date'])
        
    df['release_month'] = df['release_date'].dt.month
    df['release_quarter'] = df['release_date'].dt.quarter
    
    # Summer Blockbuster: May (5), June (6), July (7)
    df['is_summer_blockbuster'] = df['release_month'].isin([5, 6, 7]).astype(int)
    
    # Holiday Season: November (11), December (12)
    df['is_holiday_season'] = df['release_month'].isin([11, 12]).astype(int)
    
    # Franchise age in years since MCU inception (2008)
    df['years_since_start'] = df['release_year'] - 2008
    
    return df


def build_engineered_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature transformations sequentially to the DataFrame.
    """
    df_sorted = df.sort_values('mcu_timeline_order').reset_index(drop=True)
    df_feat = add_director_track_record(df_sorted)
    df_feat = add_franchise_momentum(df_feat)
    df_feat = add_temporal_features(df_feat)
    return df_feat


def get_feature_and_target_matrices(
    df: pd.DataFrame, 
    roi_threshold: float = 300.0
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """
    Extract feature matrix X, classification target y_clf, and regression target y_reg.
    Strictly verifies that no target leakage features enter X.
    
    Args:
        df (pd.DataFrame): Dataset with engineered features.
        roi_threshold (float): Percentage threshold for high ROI classification.
        
    Returns:
        Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
            X, y_clf, y_reg, feature_names
    """
    feature_names = [
        'production_budget_millions',
        'runtime_minutes',
        'phase_number',
        'imdb_rating',
        'rotten_tomatoes',
        'metacritic_score',
        'director_prev_mcu_movies',
        'prev_movie_roi',
        'cumulative_mcu_box_office',
        'release_month',
        'is_summer_blockbuster',
        'is_holiday_season',
        'years_since_start'
    ]
    
    leakage_cols = [
        'worldwide_box_office_millions', 
        'domestic_box_office_millions',
        'profit_millions', 
        'roi_percentage', 
        'domestic_percentage'
    ]
    
    # Leakage check assertion
    assert not any(col in feature_names for col in leakage_cols), "Data leakage column found in features!"
    
    X = df[feature_names].copy()
    y_clf = (df['roi_percentage'] > roi_threshold).astype(int)
    y_reg = df['worldwide_box_office_millions'].copy()
    
    return X, y_clf, y_reg, feature_names
