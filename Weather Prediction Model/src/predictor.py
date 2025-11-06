"""
Weather Prediction Interface Module
====================================
This module provides functions to load trained models and make weather predictions
based on user input. It includes input validation and confidence score display.

This is the user-facing part of the system where:
- Users input weather parameters
- The system validates inputs
- The trained model makes predictions
- Results are displayed with confidence scores

This demonstrates how machine learning models are deployed and used in practice.

Author: Weather Prediction Model Project
Purpose: Educational demonstration of model deployment and prediction
"""

import pickle
import numpy as np


# ============================================
# SECTION 1: Model Loading and Prediction
# ============================================


def load_model(filepath):
    """
    Load a trained model from a pickle file.
    
    Args:
        filepath (str): Path to the saved model file
        
    Returns:
        model: The loaded machine learning model
        
    Raises:
        FileNotFoundError: If the model file doesn't exist
    """
    try:
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        print(f"✓ Model loaded successfully from {filepath}")
        return model
    except FileNotFoundError:
        print(f"✗ Error: Model file not found at {filepath}")
        raise
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        raise


def decode_prediction(prediction, label_mapping=None):
    """
    Convert numerical prediction back to weather condition label.
    
    Args:
        prediction (int): Numerical prediction from the model
        label_mapping (dict, optional): Mapping of labels to numbers
        
    Returns:
        str: Weather condition label
    """
    # Default label mapping
    if label_mapping is None:
        label_mapping = {
            0: 'rain',
            1: 'sunny',
            2: 'cloudy',
            3: 'humid',
            4: 'hot'
        }
    
    return label_mapping.get(prediction, 'unknown')


def predict_weather(model, scaler, features, label_mapping=None):
    """
    Make a weather prediction with confidence scores.
    
    This function demonstrates the complete prediction pipeline:
    1. Extract features in correct order
    2. Scale features using the same scaler from training
    3. Make prediction using the trained model
    4. Get confidence scores (probabilities)
    5. Decode numerical prediction to human-readable label
    
    Args:
        model: Trained machine learning model
        scaler: Fitted StandardScaler for feature scaling
        features (dict): Dictionary with keys: temperature, humidity, wind_speed, pressure, cloud_cover
        label_mapping (dict, optional): Mapping of numerical predictions to labels
        
    Returns:
        tuple: (predicted_condition, confidence_scores)
            - predicted_condition (str): The predicted weather condition
            - confidence_scores (dict): Confidence scores for each weather condition
            
    Data Science Concepts:
    ----------------------
    - Prediction Pipeline: Series of steps to transform input to output
    - Feature Order: Features must be in same order as during training
    - Feature Scaling: Must use same scaler fitted on training data
    - Probability Estimates: Confidence scores showing model's certainty
    - Softmax: Converts model outputs to probabilities that sum to 1
    """
    # Extract features in the correct order
    # CRITICAL: Features must be in the same order as during training!
    feature_order = ['temperature', 'humidity', 'wind_speed', 'pressure', 'cloud_cover']
    feature_values = [features[key] for key in feature_order]
    
    # Convert to numpy array and reshape for prediction
    # reshape(1, -1) creates a 2D array with 1 row (single sample)
    # Models expect 2D input: (n_samples, n_features)
    feature_array = np.array(feature_values).reshape(1, -1)
    
    # Scale features using the provided scaler
    # IMPORTANT: Use the same scaler that was fitted on training data
    # This ensures consistent scaling between training and prediction
    scaled_features = scaler.transform(feature_array)
    
    # Make prediction
    # predict() returns the most likely class
    # [0] extracts the single prediction from the array
    prediction = model.predict(scaled_features)[0]
    
    # Get prediction probabilities (confidence scores)
    # predict_proba() returns probability for each class
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(scaled_features)[0]
    else:
        # For models without predict_proba (rare), create a simple confidence array
        # This gives 100% confidence to the predicted class
        probabilities = np.zeros(5)
        probabilities[prediction] = 1.0
    
    # Decode prediction to weather label
    # Convert numerical prediction (0-4) back to human-readable label
    predicted_condition = decode_prediction(prediction, label_mapping)
    
    # Create confidence scores dictionary
    # Convert probabilities to percentages for easier interpretation
    if label_mapping is None:
        label_mapping = {
            0: 'rain',
            1: 'sunny',
            2: 'cloudy',
            3: 'humid',
            4: 'hot'
        }
    
    confidence_scores = {
        label_mapping[i]: float(probabilities[i]) * 100
        for i in range(len(probabilities))
    }
    
    return predicted_condition, confidence_scores


# ============================================
# SECTION 2: User Input and Validation
# ============================================

def get_user_input():
    """
    Prompt user to input weather parameters.
    
    This function creates an interactive interface where users can input
    weather conditions to get predictions. It demonstrates how ML models
    are used in real-world applications.
    
    Returns:
        dict: Dictionary containing user-provided weather features
        None: If user enters invalid input
        
    Data Science Concepts:
    ----------------------
    - User Interface: How users interact with ML models
    - Input Collection: Gathering data for prediction
    - Error Handling: Gracefully handling invalid inputs
    - Feature Dictionary: Organizing input data in a structured format
    """
    print("\n" + "="*50)
    print("Enter Weather Parameters for Prediction")
    print("="*50)
    
    features = {}
    
    try:
        # Collect each feature from user input
        # float() converts string input to numerical value
        features['temperature'] = float(input("Temperature (°C, range: -20 to 50): "))
        features['humidity'] = float(input("Humidity (%, range: 0 to 100): "))
        features['wind_speed'] = float(input("Wind Speed (km/h, range: 0 to 100): "))
        features['pressure'] = float(input("Pressure (hPa, range: 950 to 1050): "))
        features['cloud_cover'] = float(input("Cloud Cover (%, range: 0 to 100): "))
    except ValueError:
        # ValueError occurs if user enters non-numerical input
        print("✗ Error: Please enter valid numerical values.")
        return None
    
    return features


def validate_input(features):
    """
    Validate that input features are within acceptable ranges.
    
    Args:
        features (dict): Dictionary of weather features
        
    Returns:
        tuple: (is_valid, error_message)
            - is_valid (bool): True if all inputs are valid
            - error_message (str): Error message if invalid, empty string if valid
    """
    if features is None:
        return False, "Invalid input format"
    
    # Define valid ranges for each feature
    valid_ranges = {
        'temperature': (-20, 50, "°C"),
        'humidity': (0, 100, "%"),
        'wind_speed': (0, 100, "km/h"),
        'pressure': (950, 1050, "hPa"),
        'cloud_cover': (0, 100, "%")
    }
    
    # Check each feature
    for feature, (min_val, max_val, unit) in valid_ranges.items():
        if feature not in features:
            return False, f"Missing feature: {feature}"
        
        value = features[feature]
        if value < min_val or value > max_val:
            return False, f"✗ {feature.replace('_', ' ').title()} must be between {min_val} and {max_val} {unit}. Got: {value}"
    
    return True, ""


def display_prediction(predicted_condition, confidence_scores):
    """
    Display the prediction result with confidence scores in a user-friendly format.
    
    Args:
        predicted_condition (str): The predicted weather condition
        confidence_scores (dict): Confidence scores for each condition
    """
    print("\n" + "="*50)
    print("PREDICTION RESULT")
    print("="*50)
    print(f"\n🌤️  Predicted Weather: {predicted_condition.upper()}")
    print(f"\n📊 Confidence Scores:")
    print("-" * 50)
    
    # Sort by confidence score (descending)
    sorted_scores = sorted(confidence_scores.items(), key=lambda x: x[1], reverse=True)
    
    for condition, score in sorted_scores:
        bar_length = int(score / 2)  # Scale to 50 characters max
        bar = "█" * bar_length
        print(f"{condition.capitalize():12} | {bar} {score:.2f}%")
    
    print("="*50)



def prediction_loop(model, scaler, label_mapping=None):
    """
    Interactive prediction loop that allows multiple predictions.
    
    Args:
        model: Trained machine learning model
        scaler: Fitted StandardScaler for feature scaling
        label_mapping (dict, optional): Mapping of numerical predictions to labels
    """
    print("\n" + "="*50)
    print("WEATHER PREDICTION SYSTEM")
    print("="*50)
    print("Make predictions based on weather parameters.")
    print("You can make multiple predictions or exit anytime.")
    
    while True:
        # Get user input
        features = get_user_input()
        
        # Validate input
        is_valid, error_message = validate_input(features)
        
        if not is_valid:
            print(f"\n{error_message}")
            print("Please try again with valid values.\n")
            
            # Ask if user wants to continue
            retry = input("\nWould you like to try again? (yes/no): ").strip().lower()
            if retry not in ['yes', 'y']:
                print("\nExiting prediction system. Goodbye!")
                break
            continue
        
        # Make prediction
        try:
            predicted_condition, confidence_scores = predict_weather(
                model, scaler, features, label_mapping
            )
            
            # Display results
            display_prediction(predicted_condition, confidence_scores)
            
        except Exception as e:
            print(f"\n✗ Error making prediction: {e}")
        
        # Ask if user wants to make another prediction
        print("\n")
        another = input("Would you like to make another prediction? (yes/no): ").strip().lower()
        if another not in ['yes', 'y']:
            print("\nThank you for using the Weather Prediction System!")
            print("Goodbye! 👋")
            break
