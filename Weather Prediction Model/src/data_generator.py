"""
Data Generator Module
=====================
Generates synthetic weather data with realistic patterns and correlations.

This module creates synthetic weather datasets for educational purposes, demonstrating
how to generate realistic data with logical relationships between features and labels.
The data generation process includes:
- Creating features with appropriate statistical distributions
- Applying rule-based logic to generate labels
- Adding realistic noise to simulate real-world variability

Author: Weather Prediction Model Project
Purpose: Educational demonstration of data generation for machine learning
"""

import pandas as pd
import numpy as np
import os


def generate_weather_data(n_samples=1000):
    """
    Generate synthetic weather data with realistic patterns.
    
    This function creates a synthetic dataset that mimics real-world weather data.
    It uses various probability distributions to generate features and applies
    rule-based logic to create labels that reflect realistic weather patterns.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate (default: 1000)
        A larger sample size provides more data for training but takes longer to generate
    
    Returns:
    --------
    pandas.DataFrame
        DataFrame containing weather features and labels with columns:
        - temperature: Temperature in Celsius (-20 to 50°C)
        - humidity: Relative humidity percentage (0-100%)
        - wind_speed: Wind speed in km/h (0-100 km/h)
        - pressure: Atmospheric pressure in hPa (950-1050 hPa)
        - cloud_cover: Cloud coverage percentage (0-100%)
        - weather_condition: Categorical label (rain, sunny, cloudy, humid, hot)
    
    Data Science Concepts:
    ----------------------
    - Normal Distribution: Used for temperature and pressure (most values near mean)
    - Exponential Distribution: Used for wind speed (most days have low wind)
    - Uniform Distribution: Used for cloud cover (equal probability across range)
    - Feature Engineering: Creating labels based on logical combinations of features
    """
    print(f"Generating {n_samples} synthetic weather data samples...")
    
    # Set random seed for reproducibility
    # This ensures the same data is generated each time for consistent results
    np.random.seed(42)
    
    # ============================================
    # SECTION 1: Generate Weather Features
    # ============================================
    # Each feature uses a different probability distribution to simulate realistic patterns
    
    # Temperature: -20°C to 50°C with normal distribution around 20°C
    # Normal distribution (Gaussian) is used because temperatures cluster around a mean value
    # Parameters: mean=20°C, standard_deviation=10°C
    temperature = np.random.normal(20, 10, n_samples)
    temperature = np.clip(temperature, -20, 50)  # Clip to realistic bounds
    
    # Humidity: 0% to 100% with normal distribution around 60%
    # Most days have moderate humidity, with fewer extremely dry or humid days
    humidity = np.random.normal(60, 20, n_samples)
    humidity = np.clip(humidity, 0, 100)  # Ensure values stay within 0-100%
    
    # Wind Speed: 0 to 100 km/h with exponential distribution (most days have low wind)
    # Exponential distribution creates more low values (calm days) and fewer high values (windy days)
    # This reflects real-world patterns where strong winds are less common
    wind_speed = np.random.exponential(15, n_samples)
    wind_speed = np.clip(wind_speed, 0, 100)
    
    # Pressure: 950 to 1050 hPa with normal distribution around 1013 hPa
    # Standard atmospheric pressure at sea level is 1013 hPa
    # Normal distribution reflects typical variations in atmospheric pressure
    pressure = np.random.normal(1013, 15, n_samples)
    pressure = np.clip(pressure, 950, 1050)
    
    # Cloud Cover: 0% to 100% with uniform distribution
    # Uniform distribution means all cloud coverage levels are equally likely
    # This simplifies the model while still providing variety
    cloud_cover = np.random.uniform(0, 100, n_samples)
    
    # ============================================
    # SECTION 2: Generate Weather Condition Labels
    # ============================================
    # Apply rule-based logic to create labels based on feature combinations
    # This simulates how weather conditions are determined by multiple factors
    
    weather_conditions = []
    
    for i in range(n_samples):
        # Apply logical rules to determine weather condition
        # Priority order matters: rain > sunny > cloudy > humid > hot
        # This ensures that more specific conditions are checked first
        
        if humidity[i] > 70 and pressure[i] < 1010:
            # High humidity + low pressure = rain
            # Low pressure systems often bring precipitation
            # High humidity means the air is saturated with moisture
            condition = 'rain'
            
        elif temperature[i] > 25 and cloud_cover[i] < 30 and humidity[i] < 50:
            # High temp + low clouds + low humidity = sunny
            # Clear skies (low cloud cover) with warm temperatures
            # Low humidity indicates dry, pleasant weather
            condition = 'sunny'
            
        elif cloud_cover[i] > 60:
            # High cloud cover = cloudy
            # When more than 60% of sky is covered, it's considered cloudy
            condition = 'cloudy'
            
        elif humidity[i] > 75:
            # Very high humidity = humid
            # High humidity makes the air feel heavy and uncomfortable
            condition = 'humid'
            
        elif temperature[i] > 30:
            # Very high temperature = hot
            # Temperatures above 30°C are considered hot
            condition = 'hot'
            
        else:
            # Default distribution for edge cases that don't fit above rules
            # This handles boundary conditions and ensures all samples get a label
            condition = np.random.choice(['sunny', 'cloudy', 'humid'], p=[0.5, 0.3, 0.2])
        
        weather_conditions.append(condition)
    
    # ============================================
    # SECTION 3: Create DataFrame and Add Noise
    # ============================================
    
    # Create DataFrame with all features and labels
    # Pandas DataFrame provides a structured way to store and manipulate tabular data
    df = pd.DataFrame({
        'temperature': temperature,
        'humidity': humidity,
        'wind_speed': wind_speed,
        'pressure': pressure,
        'cloud_cover': cloud_cover,
        'weather_condition': weather_conditions
    })
    
    # Add random noise to simulate real-world variability
    # Real-world sensor data always has some measurement error and natural variation
    # Adding noise makes the synthetic data more realistic and helps models generalize better
    noise_factor = 0.02  # 2% noise relative to standard deviation
    
    for col in ['temperature', 'humidity', 'wind_speed', 'pressure', 'cloud_cover']:
        # Generate Gaussian noise proportional to the feature's standard deviation
        # This ensures noise is scaled appropriately for each feature
        noise = np.random.normal(0, df[col].std() * noise_factor, n_samples)
        df[col] = df[col] + noise
        
        # Re-clip to ensure values stay within valid ranges after adding noise
        # This prevents impossible values (e.g., humidity > 100%)
        if col == 'temperature':
            df[col] = np.clip(df[col], -20, 50)
        elif col in ['humidity', 'cloud_cover']:
            df[col] = np.clip(df[col], 0, 100)
        elif col == 'wind_speed':
            df[col] = np.clip(df[col], 0, 100)
        elif col == 'pressure':
            df[col] = np.clip(df[col], 950, 1050)
    
    # ============================================
    # SECTION 4: Save Data to File
    # ============================================
    
    # Create data directory if it doesn't exist
    # exist_ok=True prevents errors if directory already exists
    os.makedirs('data', exist_ok=True)
    
    # Save to CSV (Comma-Separated Values) format
    # CSV is a universal format that can be opened in Excel, Python, R, etc.
    # index=False prevents pandas from saving row numbers as a column
    output_path = 'data/weather_data.csv'
    df.to_csv(output_path, index=False)
    print(f"✓ Data saved to {output_path}")
    print(f"✓ Generated {len(df)} samples with {len(df.columns)} features")
    
    return df


def display_data_statistics(df):
    """
    Calculate and display basic statistics about the dataset.
    
    This function provides descriptive statistics that help understand the data distribution.
    These statistics are essential for:
    - Verifying data quality
    - Understanding feature ranges and distributions
    - Identifying potential issues (e.g., imbalanced classes)
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Weather data DataFrame containing features and labels
    
    Data Science Concepts:
    ----------------------
    - Mean: Average value, indicates central tendency
    - Median: Middle value when sorted, robust to outliers
    - Standard Deviation: Measures spread/variability of data
    - Class Distribution: Shows balance of different weather conditions
    """
    print("\n" + "="*60)
    print("DATA STATISTICS")
    print("="*60)
    
    # Get numerical columns (exclude weather_condition which is categorical)
    # select_dtypes filters columns by data type
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    print("\nFeature Statistics:")
    print("-" * 60)
    
    for col in numerical_cols:
        mean_val = df[col].mean()
        median_val = df[col].median()
        std_val = df[col].std()
        
        print(f"\n{col.upper().replace('_', ' ')}:")
        print(f"  Mean:              {mean_val:.2f}")
        print(f"  Median:            {median_val:.2f}")
        print(f"  Standard Deviation: {std_val:.2f}")
    
    # Display label distribution
    print("\n" + "-" * 60)
    print("WEATHER CONDITION DISTRIBUTION:")
    print("-" * 60)
    
    label_counts = df['weather_condition'].value_counts().sort_index()
    total = len(df)
    
    for condition, count in label_counts.items():
        percentage = (count / total) * 100
        print(f"  {condition.capitalize():10s}: {count:4d} samples ({percentage:5.1f}%)")
    
    print("\n" + "="*60 + "\n")


# Main execution for testing
if __name__ == "__main__":
    # Generate data
    weather_df = generate_weather_data(n_samples=1000)
    
    # Display statistics
    display_data_statistics(weather_df)
    
    print("Data generation complete!")
