"""
Model Training Module
=====================
This module contains functions to train different classification models
for weather prediction.

Model training is the core of machine learning where algorithms learn patterns
from data. This module implements three different classification algorithms:
1. Decision Tree: Simple, interpretable tree-based model
2. Random Forest: Ensemble of decision trees for better accuracy
3. Logistic Regression: Linear model serving as a baseline

Each model has different strengths and weaknesses, and comparing them helps
us understand which approach works best for our weather prediction task.

Author: Weather Prediction Model Project
Purpose: Educational demonstration of model training techniques
"""

import pickle
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


# ============================================
# SECTION 1: Model Training Functions
# ============================================


def train_decision_tree(X_train, y_train):
    """
    Train a Decision Tree classifier for weather prediction.
    
    Decision Trees work by:
    1. Splitting data based on feature values
    2. Creating a tree structure of decisions
    3. Making predictions by following the tree from root to leaf
    
    Advantages:
    - Easy to understand and visualize
    - No need for feature scaling
    - Can capture non-linear relationships
    
    Disadvantages:
    - Prone to overfitting (we control this with hyperparameters)
    - Can be unstable (small data changes can change the tree)
    
    Parameters:
    -----------
    X_train : array-like
        Training features (scaled or unscaled)
    y_train : array-like
        Training labels (encoded as integers)
    
    Returns:
    --------
    DecisionTreeClassifier
        Trained Decision Tree model
        
    Data Science Concepts:
    ----------------------
    - Hyperparameters: Settings that control model behavior (not learned from data)
    - max_depth: Maximum depth of tree (prevents overfitting)
    - min_samples_split: Minimum samples required to split a node (prevents overfitting)
    - Overfitting: When model learns training data too well and fails on new data
    - random_state: Ensures reproducible results
    """
    print("\n[Training] Starting Decision Tree training...")
    
    # Initialize Decision Tree with appropriate hyperparameters
    # These hyperparameters are chosen to balance model complexity and generalization
    model = DecisionTreeClassifier(
        max_depth=10,  # Limits tree depth to prevent overfitting
        min_samples_split=20,  # Requires at least 20 samples to split a node
        random_state=42  # For reproducibility
    )
    
    # Train the model using the fit() method
    # The model learns patterns by recursively splitting the data
    model.fit(X_train, y_train)
    
    print("[Training] Decision Tree training completed successfully!")
    return model


def train_random_forest(X_train, y_train):
    """
    Train a Random Forest classifier for weather prediction.
    
    Random Forest is an ensemble method that:
    1. Creates multiple decision trees (a "forest")
    2. Each tree is trained on a random subset of data
    3. Final prediction is made by majority vote
    
    This is called "bagging" (Bootstrap Aggregating).
    
    Advantages:
    - More accurate than single decision trees
    - Less prone to overfitting
    - Provides feature importance scores
    - Robust to outliers and noise
    
    Disadvantages:
    - Slower to train and predict than single trees
    - Less interpretable (can't visualize 100 trees easily)
    - Requires more memory
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training labels
    
    Returns:
    --------
    RandomForestClassifier
        Trained Random Forest model
        
    Data Science Concepts:
    ----------------------
    - Ensemble Learning: Combining multiple models for better performance
    - Bagging: Training multiple models on random subsets of data
    - n_estimators: Number of trees in the forest (more trees = better but slower)
    - Majority Vote: Each tree votes, final prediction is the most common vote
    - Feature Importance: Random Forest can tell us which features matter most
    """
    print("\n[Training] Starting Random Forest training...")
    
    # Initialize Random Forest with appropriate hyperparameters
    model = RandomForestClassifier(
        n_estimators=100,  # Use 100 decision trees in the forest
        max_depth=10,  # Limits tree depth to prevent overfitting
        random_state=42  # For reproducibility
    )
    
    # Train the model
    # This trains 100 separate decision trees on random subsets of the data
    model.fit(X_train, y_train)
    
    print("[Training] Random Forest training completed successfully!")
    return model


def train_logistic_regression(X_train, y_train):
    """
    Train a Logistic Regression classifier for weather prediction.
    This serves as a baseline model for comparison.
    
    Despite its name, Logistic Regression is used for classification, not regression!
    It works by:
    1. Computing a linear combination of features
    2. Applying a logistic (sigmoid) function to get probabilities
    3. Predicting the class with highest probability
    
    Advantages:
    - Fast to train and predict
    - Works well when classes are linearly separable
    - Provides probability estimates
    - Less prone to overfitting than complex models
    
    Disadvantages:
    - Assumes linear relationship between features and log-odds
    - May underperform on complex, non-linear problems
    - Requires feature scaling for best performance
    
    Parameters:
    -----------
    X_train : array-like
        Training features (should be scaled for best results)
    y_train : array-like
        Training labels
    
    Returns:
    --------
    LogisticRegression
        Trained Logistic Regression model
        
    Data Science Concepts:
    ----------------------
    - Linear Model: Makes predictions using weighted sum of features
    - Baseline Model: Simple model used as a reference point for comparison
    - multi_class='multinomial': Handles multiple classes (not just binary)
    - Convergence: Iterative optimization process to find best weights
    - max_iter: Maximum number of iterations for optimization algorithm
    - Probability Estimates: Model outputs confidence scores for each class
    """
    print("\n[Training] Starting Logistic Regression training...")
    
    # Initialize Logistic Regression with appropriate hyperparameters
    model = LogisticRegression(
        multi_class='multinomial',  # For multi-class classification (5 weather conditions)
        max_iter=1000,  # Maximum iterations for convergence
        random_state=42  # For reproducibility
    )
    
    # Train the model
    # The model learns optimal weights for each feature through iterative optimization
    model.fit(X_train, y_train)
    
    print("[Training] Logistic Regression training completed successfully!")
    return model


# ============================================
# SECTION 2: Model Persistence
# ============================================

def save_model(model, filepath):
    """
    Save a trained model to disk using pickle.
    
    Model persistence allows us to:
    - Save trained models for later use
    - Avoid retraining models every time
    - Share models with others
    - Deploy models to production
    
    Pickle is Python's standard serialization library that converts
    Python objects into byte streams that can be saved to files.
    
    Parameters:
    -----------
    model : sklearn model object
        Trained model to save
    filepath : str
        Path where the model should be saved (e.g., 'models/my_model.pkl')
        
    Data Science Concepts:
    ----------------------
    - Model Persistence: Saving trained models for future use
    - Serialization: Converting objects to a format that can be stored
    - Pickle: Python's built-in serialization format
    - 'wb' mode: Write Binary mode for saving binary data
    - Deployment: Using saved models in production applications
    """
    try:
        # Open file in write-binary mode and save the model
        # 'wb' = write binary mode (pickle creates binary files)
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        print(f"[Save] Model saved successfully to {filepath}")
    except Exception as e:
        print(f"[Error] Failed to save model to {filepath}: {str(e)}")
        raise
