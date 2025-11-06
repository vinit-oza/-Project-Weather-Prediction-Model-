"""
Data Preprocessing Module
==========================
This module handles data loading, cleaning, and preparation for machine learning.

Data preprocessing is a critical step in the machine learning pipeline. Raw data often
contains issues like missing values, inconsistent scales, and categorical variables that
need to be transformed before training models. This module provides functions for:
- Loading data from files
- Detecting and handling missing values
- Encoding categorical labels to numerical values
- Splitting data into training and testing sets
- Scaling features to standardized ranges
- Creating visualizations for data exploration

Author: Weather Prediction Model Project
Purpose: Educational demonstration of data preprocessing techniques
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================================
# SECTION 1: Data Loading and Cleaning
# ============================================


def load_data(filepath):
    """
    Load weather data from CSV file.
    
    This function reads a CSV file and loads it into a pandas DataFrame.
    DataFrames provide a powerful way to manipulate and analyze tabular data.
    
    Args:
        filepath (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded weather data
        
    Data Science Concepts:
    ----------------------
    - CSV (Comma-Separated Values): A common format for storing tabular data
    - DataFrame: A 2D labeled data structure with columns of potentially different types
    - Shape: Tuple showing (number of rows, number of columns)
    """
    print(f"Loading data from {filepath}...")
    try:
        # Read CSV file into DataFrame
        # pandas automatically infers data types for each column
        df = pd.read_csv(filepath)
        
        # Display basic information about the loaded data
        print(f"Data loaded successfully! Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        return df
        
    except FileNotFoundError:
        print(f"Error: File {filepath} not found.")
        raise
    except Exception as e:
        print(f"Error loading data: {e}")
        raise


def check_missing_values(df):
    """
    Check for missing values in the dataset and display a report.
    
    Missing values (NaN, None, null) are common in real-world datasets and can occur due to:
    - Sensor failures or measurement errors
    - Data entry mistakes
    - Data corruption during transfer
    
    Identifying missing values is the first step before deciding how to handle them.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Data Science Concepts:
    ----------------------
    - Missing Values: Absent data points that need to be handled before modeling
    - Data Quality: Assessing completeness and reliability of the dataset
    - Percentage: Helps understand the severity of missing data (>5% is often concerning)
    """
    print("\n=== Missing Values Report ===")
    
    # Count missing values in each column
    # isnull() returns True for missing values, sum() counts them
    missing_counts = df.isnull().sum()
    
    # Calculate percentage of missing values
    # This helps assess the severity of the problem
    missing_percentages = (df.isnull().sum() / len(df)) * 100
    
    # Create a summary DataFrame for easy viewing
    missing_df = pd.DataFrame({
        'Missing Count': missing_counts,
        'Percentage': missing_percentages
    })
    
    print(missing_df)
    
    # Provide overall assessment
    total_missing = missing_counts.sum()
    if total_missing == 0:
        print("✓ No missing values found in the dataset!")
    else:
        print(f"⚠ Total missing values: {total_missing}")


def handle_missing_values(df):
    """
    Handle missing values using median imputation for numerical features.
    
    There are several strategies for handling missing values:
    1. Deletion: Remove rows/columns with missing values (loses data)
    2. Mean Imputation: Replace with average value (sensitive to outliers)
    3. Median Imputation: Replace with middle value (robust to outliers) ← We use this
    4. Mode Imputation: Replace with most frequent value (for categorical data)
    5. Advanced: Use ML models to predict missing values
    
    We use median imputation because it's simple, effective, and robust to outliers.
    
    Args:
        df (pd.DataFrame): Input dataframe with potential missing values
        
    Returns:
        pd.DataFrame: Cleaned dataframe with no missing values
        
    Data Science Concepts:
    ----------------------
    - Imputation: The process of replacing missing values with substituted values
    - Median: Middle value when data is sorted, less affected by extreme values than mean
    - Mode: Most frequently occurring value, best for categorical data
    - Robustness: Median is more robust to outliers than mean
    """
    print("\n=== Handling Missing Values ===")
    
    # Create a copy to avoid modifying the original DataFrame
    # This is a best practice in data science to preserve original data
    df_cleaned = df.copy()
    
    # Get numerical columns (exclude the label column if present)
    # Numerical features require different handling than categorical features
    numerical_cols = df_cleaned.select_dtypes(include=[np.number]).columns
    
    # Handle numerical columns with median imputation
    for col in numerical_cols:
        if df_cleaned[col].isnull().sum() > 0:
            # Calculate median (50th percentile)
            # Median is preferred over mean because it's not affected by outliers
            median_value = df_cleaned[col].median()
            df_cleaned[col].fillna(median_value, inplace=True)
            print(f"Filled {col} missing values with median: {median_value:.2f}")
    
    # For categorical columns, use mode (most frequent value)
    # Mode is appropriate for categorical data where mean/median don't make sense
    categorical_cols = df_cleaned.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df_cleaned[col].isnull().sum() > 0:
            mode_value = df_cleaned[col].mode()[0]  # mode() returns a Series, take first value
            df_cleaned[col].fillna(mode_value, inplace=True)
            print(f"Filled {col} missing values with mode: {mode_value}")
    
    print("✓ Missing values handled successfully!")
    return df_cleaned


def encode_labels(df, label_column='weather_condition'):
    """
    Encode categorical weather labels to numerical values.
    
    Machine learning algorithms work with numbers, not text. We need to convert
    categorical labels (like 'rain', 'sunny') into numerical values (0, 1, 2, etc.).
    This process is called label encoding or ordinal encoding.
    
    Example transformation:
    'rain' → 0, 'sunny' → 1, 'cloudy' → 2, 'humid' → 3, 'hot' → 4
    
    Args:
        df (pd.DataFrame): Input dataframe
        label_column (str): Name of the label column to encode
        
    Returns:
        tuple: (encoded_df, label_mapping)
            - encoded_df: DataFrame with encoded labels
            - label_mapping: Dictionary mapping labels to numbers
            
    Data Science Concepts:
    ----------------------
    - Label Encoding: Converting categorical labels to numerical values
    - Mapping: Creating a dictionary to track the encoding scheme
    - Reversibility: We can decode numbers back to original labels using reverse mapping
    - Sorted Labels: Ensures consistent encoding across different runs
    """
    print(f"\n=== Encoding Labels ===")
    df_encoded = df.copy()
    
    # Create label mapping
    # Sort labels alphabetically to ensure consistent encoding
    unique_labels = sorted(df[label_column].unique())
    
    # Create dictionary mapping each label to a unique integer
    # enumerate() provides both index and value
    label_mapping = {label: idx for idx, label in enumerate(unique_labels)}
    
    # Create reverse mapping for decoding predictions back to labels
    # This is useful when displaying predictions to users
    reverse_mapping = {idx: label for label, idx in label_mapping.items()}
    
    # Encode the labels using the mapping
    # map() applies the mapping to each value in the column
    df_encoded[label_column] = df[label_column].map(label_mapping)
    
    print(f"Label mapping: {label_mapping}")
    print(f"✓ Labels encoded successfully!")
    
    return df_encoded, label_mapping


def split_data(df, label_column='weather_condition', test_size=0.3, random_state=42):
    """
    Split data into training and testing sets (70/30 split).
    
    Why split data?
    - Training Set: Used to train the model (learn patterns)
    - Testing Set: Used to evaluate the model (test on unseen data)
    - This prevents overfitting and gives an honest assessment of model performance
    
    Common split ratios: 80/20, 70/30, 60/40 (train/test)
    We use 70/30 which balances having enough training data with robust testing.
    
    Args:
        df (pd.DataFrame): Input dataframe with features and labels
        label_column (str): Name of the label column
        test_size (float): Proportion of data for testing (default: 0.3)
        random_state (int): Random seed for reproducibility
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
            - X_train: Training features
            - X_test: Testing features
            - y_train: Training labels
            - y_test: Testing labels
            
    Data Science Concepts:
    ----------------------
    - Train/Test Split: Dividing data to train and evaluate models separately
    - Features (X): Input variables used to make predictions
    - Labels (y): Target variable we want to predict
    - Stratification: Maintains class distribution in both train and test sets
    - Random State: Ensures reproducible splits across different runs
    - Overfitting: When a model learns training data too well and fails on new data
    """
    print(f"\n=== Splitting Data ===")
    
    # Separate features (X) and labels (y)
    # Features are the input variables, labels are what we want to predict
    X = df.drop(columns=[label_column])  # All columns except the label
    y = df[label_column]  # Only the label column
    
    # Split the data using scikit-learn's train_test_split
    # stratify=y ensures each class is proportionally represented in both sets
    # This is important for imbalanced datasets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size,  # 30% for testing
        random_state=random_state,  # For reproducibility
        stratify=y  # Maintain class distribution
    )
    
    print(f"Training set shape: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"Testing set shape: X_test={X_test.shape}, y_test={y_test.shape}")
    print(f"Train/Test split: {(1-test_size)*100:.0f}% / {test_size*100:.0f}%")
    print("✓ Data split successfully!")
    
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """
    Standardize features using StandardScaler (mean=0, std=1).
    
    Why scale features?
    - Different features have different ranges (e.g., temperature: -20 to 50, pressure: 950 to 1050)
    - Many ML algorithms perform better when features are on similar scales
    - Prevents features with larger ranges from dominating the model
    
    StandardScaler transforms each feature to have:
    - Mean (μ) = 0
    - Standard Deviation (σ) = 1
    
    Formula: z = (x - μ) / σ
    
    IMPORTANT: We fit the scaler ONLY on training data to prevent data leakage!
    Then we use the same transformation on test data.
    
    Args:
        X_train (pd.DataFrame): Training features
        X_test (pd.DataFrame): Testing features
        
    Returns:
        tuple: (X_train_scaled, X_test_scaled, scaler)
            - X_train_scaled: Scaled training features
            - X_test_scaled: Scaled testing features
            - scaler: Fitted StandardScaler object for future use
            
    Data Science Concepts:
    ----------------------
    - Feature Scaling: Transforming features to similar ranges
    - Standardization: Transforming to mean=0, std=1 (z-score normalization)
    - Data Leakage: When test data information leaks into training (BAD!)
    - Fit vs Transform: fit() learns parameters, transform() applies them
    - Why fit only on train: Test data should be "unseen" during training
    """
    print(f"\n=== Scaling Features ===")
    
    # Initialize the StandardScaler
    # This will learn the mean and standard deviation from training data
    scaler = StandardScaler()
    
    # Fit on training data and transform both sets
    # fit_transform() = fit() + transform() in one step
    # CRITICAL: We only fit on training data to avoid data leakage
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Transform test data using the same scaler (fitted on training data)
    # This ensures test data is scaled consistently with training data
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrames to preserve column names and indices
    # This makes the data easier to work with and debug
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    
    # Verify scaling worked correctly
    # Training data should have mean ≈ 0 and std ≈ 1
    # Test data will have slightly different values (this is expected and correct!)
    print(f"Features scaled using StandardScaler")
    print(f"Training set - Mean: {X_train_scaled.mean().mean():.4f}, Std: {X_train_scaled.std().mean():.4f}")
    print(f"Testing set - Mean: {X_test_scaled.mean().mean():.4f}, Std: {X_test_scaled.std().mean():.4f}")
    print("✓ Features scaled successfully!")
    
    return X_train_scaled, X_test_scaled, scaler


# ============================================
# SECTION 2: Data Visualization Functions
# ============================================
# Visualizations help us understand data patterns, distributions, and relationships
# These are essential for exploratory data analysis (EDA)

def plot_feature_distributions(df, label_column='weather_condition', save_dir='visualizations'):
    """
    Create histograms showing the distribution of each numerical feature.
    
    Args:
        df (pd.DataFrame): Input dataframe with features
        label_column (str): Name of the label column to exclude from plotting
        save_dir (str): Directory to save the plot
    """
    print("\n=== Creating Feature Distribution Plots ===")
    
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Get numerical columns (exclude label column)
    numerical_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                      if col != label_column]
    
    # Create subplots for each feature
    n_features = len(numerical_cols)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    fig.suptitle('Feature Distributions', fontsize=16, fontweight='bold')
    
    # Flatten axes array for easier iteration
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    # Plot histogram for each feature
    for idx, col in enumerate(numerical_cols):
        axes[idx].hist(df[col], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'{col.replace("_", " ").title()}', fontweight='bold')
        axes[idx].set_xlabel('Value')
        axes[idx].set_ylabel('Frequency')
        axes[idx].grid(axis='y', alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    # Save the plot
    save_path = os.path.join(save_dir, 'feature_distributions.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Feature distribution plot saved to {save_path}")
    plt.close()


def plot_correlation_heatmap(df, label_column='weather_condition', save_dir='visualizations'):
    """
    Create a correlation heatmap showing relationships between features.
    
    Args:
        df (pd.DataFrame): Input dataframe with features
        label_column (str): Name of the label column to exclude from correlation
        save_dir (str): Directory to save the plot
    """
    print("\n=== Creating Correlation Heatmap ===")
    
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Get numerical columns (exclude label column)
    numerical_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                      if col != label_column]
    
    # Calculate correlation matrix
    correlation_matrix = df[numerical_cols].corr()
    
    # Create heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, 
                annot=True, 
                fmt='.2f', 
                cmap='coolwarm', 
                center=0,
                square=True,
                linewidths=1,
                cbar_kws={'label': 'Correlation Coefficient'})
    
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    # Save the plot
    save_path = os.path.join(save_dir, 'correlation_heatmap.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Correlation heatmap saved to {save_path}")
    plt.close()


def plot_boxplots(df, label_column='weather_condition', save_dir='visualizations'):
    """
    Create box plots for outlier visualization in each numerical feature.
    
    Args:
        df (pd.DataFrame): Input dataframe with features
        label_column (str): Name of the label column to exclude from plotting
        save_dir (str): Directory to save the plot
    """
    print("\n=== Creating Box Plots for Outlier Detection ===")
    
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Get numerical columns (exclude label column)
    numerical_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                      if col != label_column]
    
    # Create subplots for each feature
    n_features = len(numerical_cols)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    fig.suptitle('Box Plots - Outlier Detection', fontsize=16, fontweight='bold')
    
    # Flatten axes array for easier iteration
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    # Plot box plot for each feature
    for idx, col in enumerate(numerical_cols):
        axes[idx].boxplot(df[col].dropna(), vert=True, patch_artist=True,
                          boxprops=dict(facecolor='lightblue', alpha=0.7),
                          medianprops=dict(color='red', linewidth=2),
                          whiskerprops=dict(color='blue'),
                          capprops=dict(color='blue'))
        axes[idx].set_title(f'{col.replace("_", " ").title()}', fontweight='bold')
        axes[idx].set_ylabel('Value')
        axes[idx].grid(axis='y', alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    # Save the plot
    save_path = os.path.join(save_dir, 'boxplots_outliers.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Box plots saved to {save_path}")
    plt.close()
