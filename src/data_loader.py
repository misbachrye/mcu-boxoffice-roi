"""
Data Loader & Dataset Validation Module
Handles reading raw CSV data, data integrity checks, and chronological train/test splitting.
"""

from typing import Tuple
import pandas as pd
import numpy as np


def load_dataset(file_path: str = 'marvel_movies_dataset.csv') -> pd.DataFrame:
    """
    Load the MCU movies dataset and perform initial datetime standardization.
    
    Args:
        file_path (str): Path to the marvel_movies_dataset.csv file.
        
    Returns:
        pd.DataFrame: Cleaned DataFrame with formatted release_date and high_roi column.
    """
    df = pd.read_csv(file_path)
    
    # Standardize release_date to datetime
    df['release_date'] = pd.to_datetime(df['release_date'])
    
    # Sort chronologically by timeline order
    df = df.sort_values('mcu_timeline_order').reset_index(drop=True)
    
    # Binary classification target default (>300% ROI)
    df['high_roi'] = (df['roi_percentage'] > 300.0).astype(int)
    
    return df


def validate_dataset(df: pd.DataFrame) -> bool:
    """
    Perform sanity and integrity assertions on the raw dataset.
    
    Args:
        df (pd.DataFrame): MCU DataFrame.
        
    Returns:
        bool: True if all checks pass.
    """
    required_cols = [
        'movie_id', 'movie_title', 'release_date', 'release_year',
        'mcu_timeline_order', 'phase', 'phase_number', 'director',
        'lead_actor', 'runtime_minutes', 'production_budget_millions',
        'worldwide_box_office_millions', 'domestic_box_office_millions',
        'profit_millions', 'roi_percentage', 'domestic_percentage',
        'imdb_rating', 'rotten_tomatoes', 'metacritic_score'
    ]
    
    # Check column presence
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Check missing values
    null_counts = df.isnull().sum().sum()
    if null_counts > 0:
        raise ValueError(f"Dataset contains {null_counts} null values!")
    
    # Check duplicates
    if df['movie_id'].duplicated().any():
        raise ValueError("Duplicate movie_id found!")
        
    # Check observation count (should be 34)
    if len(df) != 34:
        raise ValueError(f"Expected 34 movies, found {len(df)}")
        
    print(f"Validation successful: {len(df)} movies loaded with 0 missing values.")
    return True


def get_train_test_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Out-of-Time Validation Split:
    - Training: Phase 1 to Phase 3 (23 movies, 2008-2019)
    - Testing: Phase 4 to Phase 5 (11 movies, 2021-2024)
    
    Args:
        df (pd.DataFrame): MCU DataFrame.
        
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (df_train, df_test)
    """
    df_train = df[df['phase_number'] <= 3].copy().reset_index(drop=True)
    df_test = df[df['phase_number'] >= 4].copy().reset_index(drop=True)
    
    assert len(df_train) == 23, f"Expected 23 training movies, got {len(df_train)}"
    assert len(df_test) == 11, f"Expected 11 testing movies, got {len(df_test)}"
    
    return df_train, df_test
