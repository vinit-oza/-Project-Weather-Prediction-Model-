"""
Weather Prediction Model - Main Execution Script
=================================================

This script orchestrates the complete machine learning workflow, demonstrating
the end-to-end process of building a classification model:

1. Data Generation/Loading: Create or load synthetic weather data
2. Data Preprocessing: Clean, encode, split, and scale the data
3. Data Visualization: Explore data patterns and distributions
4. Model Training: Train three different classification algorithms
5. Model Evaluation: Calculate metrics and create visualizations
6. Model Comparison: Compare all models to find the best performer
7. Best Model Selection: Automatically select the highest-performing model
8. Interactive Prediction: Allow users to make predictions with the best model

This demonstrates the complete data science workflow from raw data to deployment.

Author: Weather Prediction Model Project
Purpose: Educational demonstration of machine learning workflow
"""

import os
import sys

# Add src directory to path for imports
# This allows us to import modules from the src/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_generator import generate_weather_data, display_data_statistics
from data_preprocessor import (
    load_data, check_missing_values, handle_missing_values,
    encode_labels, split_data, scale_features,
    plot_feature_distributions, plot_correlation_heatmap, plot_boxplots
)
from model_trainer import (
    train_decision_tree, train_random_forest, train_logistic_regression,
    save_model
)
from model_evaluator import (
    evaluate_model, compare_models, plot_confusion_matrix,
    plot_model_comparison, plot_feature_importance, select_best_model
)
from predictor import load_model, prediction_loop


def main():
    """
    Main execution function that orchestrates the entire workflow.
    
    This function demonstrates the complete machine learning pipeline:
    - Data preparation
    - Exploratory data analysis
    - Model training and evaluation
    - Model deployment (prediction interface)
    
    Each step builds on the previous one, showing how data flows through
    a typical machine learning project.
    
    Data Science Concepts:
    ----------------------
    - ML Pipeline: Series of steps from raw data to predictions
    - Workflow Orchestration: Coordinating multiple steps in correct order
    - Reproducibility: Same inputs produce same outputs (via random_state)
    - Best Practices: Separating concerns into modular functions
    """
    print("\n" + "="*70)
    print(" "*15 + "WEATHER PREDICTION MODEL")
    print(" "*10 + "Educational Data Science Project")
    print("="*70 + "\n")
    
    # ========================================
    # STEP 1: Data Generation/Loading
    # ========================================
    # First step in any ML project: Get the data!
    # We either generate synthetic data or load existing data
    print("STEP 1: DATA GENERATION AND LOADING")
    print("-" * 70)
    
    data_path = 'data/weather_data.csv'
    
    # Check if data already exists
    if os.path.exists(data_path):
        print(f"Found existing data at {data_path}")
        user_choice = input("Would you like to (1) Use existing data or (2) Generate new data? Enter 1 or 2: ").strip()
        
        if user_choice == '2':
            print("\nGenerating new weather data...")
            weather_df = generate_weather_data(n_samples=1000)
        else:
            print("\nLoading existing weather data...")
            weather_df = load_data(data_path)
    else:
        print("No existing data found. Generating new weather data...")
        weather_df = generate_weather_data(n_samples=1000)
    
    # Display data statistics
    display_data_statistics(weather_df)
    
    # ========================================
    # STEP 2: Data Preprocessing
    # ========================================
    # Clean and prepare data for machine learning
    # This is often the most time-consuming part of ML projects!
    print("\nSTEP 2: DATA PREPROCESSING")
    print("-" * 70)
    
    # Check for missing values
    check_missing_values(weather_df)
    
    # Handle missing values if any
    weather_df = handle_missing_values(weather_df)
    
    # Encode labels
    weather_df_encoded, label_mapping = encode_labels(weather_df, 'weather_condition')
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = split_data(weather_df_encoded, 'weather_condition', test_size=0.3)
    
    # Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # ========================================
    # STEP 3: Data Visualization
    # ========================================
    # Exploratory Data Analysis (EDA) helps us understand the data
    # Visualizations reveal patterns, outliers, and relationships
    print("\nSTEP 3: DATA VISUALIZATION")
    print("-" * 70)
    
    # Create visualizations for data exploration
    plot_feature_distributions(weather_df, 'weather_condition')
    plot_correlation_heatmap(weather_df, 'weather_condition')
    plot_boxplots(weather_df, 'weather_condition')
    
    print("\n✓ All data visualizations created and saved to 'visualizations/' directory")
    
    # ========================================
    # STEP 4: Model Training
    # ========================================
    # Train multiple models to compare different algorithms
    # Each model learns patterns from the training data
    print("\n" + "="*70)
    print("STEP 4: MODEL TRAINING")
    print("="*70)
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Train Decision Tree
    print("\n[1/3] Training Decision Tree Classifier...")
    dt_model = train_decision_tree(X_train_scaled, y_train)
    save_model(dt_model, 'models/decision_tree_model.pkl')
    
    # Train Random Forest
    print("\n[2/3] Training Random Forest Classifier...")
    rf_model = train_random_forest(X_train_scaled, y_train)
    save_model(rf_model, 'models/random_forest_model.pkl')
    
    # Train Logistic Regression
    print("\n[3/3] Training Logistic Regression Classifier...")
    lr_model = train_logistic_regression(X_train_scaled, y_train)
    save_model(lr_model, 'models/logistic_regression_model.pkl')
    
    print("\n✓ All models trained and saved successfully!")
    
    # ========================================
    # STEP 5: Model Evaluation
    # ========================================
    # Evaluate models on unseen test data to assess generalization
    # Multiple metrics provide different perspectives on performance
    print("\n" + "="*70)
    print("STEP 5: MODEL EVALUATION AND COMPARISON")
    print("="*70)
    
    # Evaluate all models
    models = [
        (dt_model, 'Decision Tree'),
        (rf_model, 'Random Forest'),
        (lr_model, 'Logistic Regression')
    ]
    
    metrics_list = []
    
    # Create reverse label mapping for visualization
    reverse_label_mapping = {v: k for k, v in label_mapping.items()}
    label_names = [reverse_label_mapping[i] for i in sorted(reverse_label_mapping.keys())]
    
    for model, model_name in models:
        # Evaluate model
        metrics = evaluate_model(model, X_test_scaled, y_test, model_name)
        metrics_list.append(metrics)
        
        # Create confusion matrix visualization
        plot_confusion_matrix(y_test, metrics['y_pred'], label_names, model_name)
        
        # Create feature importance plot for tree-based models
        if model_name in ['Decision Tree', 'Random Forest']:
            plot_feature_importance(model, X_train.columns.tolist(), model_name)
    
    # Compare all models
    compare_models(metrics_list)
    
    # Create model comparison visualization
    plot_model_comparison(metrics_list)
    
    print("\n✓ All evaluation visualizations created and saved to 'visualizations/' directory")
    
    # ========================================
    # STEP 6: Best Model Selection
    # ========================================
    # Select the best performing model based on accuracy
    # In practice, you might consider other factors like speed, interpretability
    print("\n" + "="*70)
    print("STEP 6: BEST MODEL SELECTION")
    print("="*70)
    
    best_model_metrics = select_best_model(metrics_list)
    
    # Get the best model object
    best_model_name = best_model_metrics['model_name']
    best_model = None
    for model, model_name in models:
        if model_name == best_model_name:
            best_model = model
            break
    
    # ========================================
    # STEP 7: Interactive Prediction
    # ========================================
    # Deploy the model: Allow users to make predictions
    # This demonstrates how ML models are used in production
    print("\n" + "="*70)
    print("STEP 7: INTERACTIVE WEATHER PREDICTION")
    print("="*70)
    
    print(f"\nUsing the best model ({best_model_name}) for predictions...")
    print("You can now input weather parameters to predict weather conditions.")
    
    # Ask user if they want to make predictions
    start_predictions = input("\nWould you like to start making predictions? (yes/no): ").strip().lower()
    
    if start_predictions in ['yes', 'y']:
        # Start prediction loop with best model
        prediction_loop(best_model, scaler, reverse_label_mapping)
    else:
        print("\nSkipping prediction interface.")
    
    # ========================================
    # Completion Message
    # ========================================
    print("\n" + "="*70)
    print(" "*20 + "WORKFLOW COMPLETE!")
    print("="*70)
    print("\nSummary:")
    print(f"  ✓ Data generated/loaded: {len(weather_df)} samples")
    print(f"  ✓ Models trained: 3 (Decision Tree, Random Forest, Logistic Regression)")
    print(f"  ✓ Best model: {best_model_name} (Accuracy: {best_model_metrics['accuracy']:.4f})")
    print(f"  ✓ Visualizations saved: visualizations/ directory")
    print(f"  ✓ Models saved: models/ directory")
    print("\nYou can run this script again to:")
    print("  - Generate new data")
    print("  - Retrain models")
    print("  - Make new predictions")
    print("\nThank you for using the Weather Prediction Model!")
    print("="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user. Exiting gracefully...")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n✗ An error occurred: {e}")
        print("Please check the error message and try again.")
        sys.exit(1)
