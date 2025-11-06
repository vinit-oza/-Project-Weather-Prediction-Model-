"""
Model Evaluation Module
========================
This module contains functions to evaluate and compare classification models
for weather prediction.

Model evaluation is crucial for understanding how well our models perform.
We use multiple metrics because each tells us something different:
- Accuracy: Overall correctness
- Precision: How many predicted positives are actually positive
- Recall: How many actual positives we correctly identified
- F1-Score: Harmonic mean of precision and recall

This module also creates visualizations to help interpret model performance,
including confusion matrices and comparison charts.

Author: Weather Prediction Model Project
Purpose: Educational demonstration of model evaluation techniques
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# ============================================
# SECTION 1: Model Evaluation Functions
# ============================================


def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate a trained model on test data and calculate performance metrics.
    
    We use multiple metrics to get a complete picture of model performance:
    
    1. Accuracy: (TP + TN) / Total
       - Percentage of correct predictions
       - Can be misleading with imbalanced classes
    
    2. Precision: TP / (TP + FP)
       - Of all positive predictions, how many were correct?
       - Important when false positives are costly
    
    3. Recall (Sensitivity): TP / (TP + FN)
       - Of all actual positives, how many did we find?
       - Important when false negatives are costly
    
    4. F1-Score: 2 * (Precision * Recall) / (Precision + Recall)
       - Harmonic mean of precision and recall
       - Balances both metrics
    
    Where: TP=True Positive, TN=True Negative, FP=False Positive, FN=False Negative
    
    Parameters:
    -----------
    model : sklearn model object
        Trained model to evaluate
    X_test : array-like
        Testing features
    y_test : array-like
        True labels for testing data
    model_name : str
        Name of the model for display purposes
    
    Returns:
    --------
    dict
        Dictionary containing all evaluation metrics and predictions
        
    Data Science Concepts:
    ----------------------
    - Classification Metrics: Measures of model performance
    - Macro Average: Calculate metric for each class, then average (treats all classes equally)
    - Confusion Matrix: Table showing correct and incorrect predictions for each class
    - Test Set: Unseen data used to evaluate model generalization
    """
    print(f"\n[Evaluation] Evaluating {model_name}...")
    
    # Make predictions on test data
    # The model has never seen this data during training
    y_pred = model.predict(X_test)
    
    # Calculate classification metrics
    # average='macro': Calculate metric for each class separately, then average
    # This treats all classes equally regardless of their frequency
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    
    # Generate confusion matrix
    # Shows how many samples of each class were predicted as each class
    cm = confusion_matrix(y_test, y_pred)
    
    # Create metrics dictionary for easy access and comparison
    metrics = {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'y_pred': y_pred
    }
    
    # Display metrics in a readable format
    print(f"[Evaluation] {model_name} Results:")
    print(f"  Accuracy:  {accuracy:.4f} (Overall correctness)")
    print(f"  Precision: {precision:.4f} (Positive prediction accuracy)")
    print(f"  Recall:    {recall:.4f} (True positive detection rate)")
    print(f"  F1-Score:  {f1:.4f} (Balance of precision and recall)")
    
    return metrics


def compare_models(metrics_list):
    """
    Display a comparison of multiple models' performance metrics.
    
    Comparing multiple models helps us:
    - Identify which algorithm works best for our problem
    - Understand trade-offs between different approaches
    - Make informed decisions about model selection
    
    Parameters:
    -----------
    metrics_list : list of dict
        List of metrics dictionaries from evaluate_model()
        Each dictionary contains performance metrics for one model
        
    Data Science Concepts:
    ----------------------
    - Model Comparison: Evaluating multiple algorithms to find the best one
    - Baseline Model: Simple model (like Logistic Regression) used as reference
    - Performance Trade-offs: Some models may be more accurate but slower
    - No Free Lunch: No single algorithm is best for all problems
    """
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    print("Comparing all models to identify the best performer")
    print("-"*70)
    
    # Print header
    print(f"{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-"*70)
    
    # Print metrics for each model
    for metrics in metrics_list:
        print(f"{metrics['model_name']:<25} "
              f"{metrics['accuracy']:<12.4f} "
              f"{metrics['precision']:<12.4f} "
              f"{metrics['recall']:<12.4f} "
              f"{metrics['f1_score']:<12.4f}")
    
    print("="*70 + "\n")



# ============================================
# SECTION 2: Visualization Functions
# ============================================

def plot_confusion_matrix(y_test, y_pred, labels, model_name, save_dir='visualizations'):
    """
    Create and save a confusion matrix visualization.
    
    Parameters:
    - y_test: True labels
    - y_pred: Predicted labels
    - labels: List of label names (e.g., ['rain', 'sunny', 'cloudy', 'humid', 'hot'])
    - model_name: Name of the model for the plot title
    - save_dir: Directory to save the plot
    """
    print(f"[Visualization] Creating confusion matrix for {model_name}...")
    
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'},
                linewidths=1, linecolor='gray')
    
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    # Save the plot
    safe_model_name = model_name.lower().replace(' ', '_')
    save_path = os.path.join(save_dir, f'confusion_matrix_{safe_model_name}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[Visualization] Confusion matrix saved to {save_path}")
    plt.close()


def plot_model_comparison(metrics_list, save_dir='visualizations'):
    """
    Create a bar chart comparing performance metrics across models.
    
    Parameters:
    - metrics_list: List of metrics dictionaries from evaluate_model()
    - save_dir: Directory to save the plot
    """
    print(f"\n[Visualization] Creating model comparison chart...")
    
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Extract data for plotting
    model_names = [m['model_name'] for m in metrics_list]
    accuracies = [m['accuracy'] for m in metrics_list]
    precisions = [m['precision'] for m in metrics_list]
    recalls = [m['recall'] for m in metrics_list]
    f1_scores = [m['f1_score'] for m in metrics_list]
    
    # Set up the bar chart
    x = np.arange(len(model_names))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Create bars for each metric
    bars1 = ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', color='#3498db')
    bars2 = ax.bar(x - 0.5*width, precisions, width, label='Precision', color='#2ecc71')
    bars3 = ax.bar(x + 0.5*width, recalls, width, label='Recall', color='#f39c12')
    bars4 = ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', color='#e74c3c')
    
    # Add value labels on bars
    def add_value_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=8)
    
    add_value_labels(bars1)
    add_value_labels(bars2)
    add_value_labels(bars3)
    add_value_labels(bars4)
    
    # Customize the chart
    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha='right')
    ax.legend(loc='lower right', fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    # Save the plot
    save_path = os.path.join(save_dir, 'model_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[Visualization] Model comparison chart saved to {save_path}")
    plt.close()


def plot_feature_importance(model, feature_names, model_name, save_dir='visualizations'):
    """
    Plot feature importance for tree-based models.
    
    Parameters:
    - model: Trained tree-based model (Decision Tree or Random Forest)
    - feature_names: List of feature names
    - model_name: Name of the model for the plot title
    - save_dir: Directory to save the plot
    """
    # Check if model has feature_importances_ attribute
    if not hasattr(model, 'feature_importances_'):
        print(f"[Visualization] {model_name} does not support feature importance visualization")
        return
    
    print(f"[Visualization] Creating feature importance plot for {model_name}...")
    
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Get feature importances
    importances = model.feature_importances_
    
    # Sort features by importance
    indices = np.argsort(importances)[::-1]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]
    
    # Create bar plot
    plt.figure(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_features)))
    bars = plt.barh(range(len(sorted_features)), sorted_importances, color=colors)
    
    plt.yticks(range(len(sorted_features)), 
               [f.replace('_', ' ').title() for f in sorted_features])
    plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
    plt.ylabel('Features', fontsize=12, fontweight='bold')
    plt.title(f'Feature Importance - {model_name}', fontsize=16, fontweight='bold', pad=20)
    plt.gca().invert_yaxis()
    
    # Add value labels
    for i, (bar, importance) in enumerate(zip(bars, sorted_importances)):
        plt.text(importance, i, f' {importance:.3f}', 
                va='center', fontsize=9)
    
    plt.grid(axis='x', alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    # Save the plot
    safe_model_name = model_name.lower().replace(' ', '_')
    save_path = os.path.join(save_dir, f'feature_importance_{safe_model_name}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[Visualization] Feature importance plot saved to {save_path}")
    plt.close()



def select_best_model(metrics_list):
    """
    Select and recommend the best performing model based on accuracy.
    
    Parameters:
    - metrics_list: List of metrics dictionaries from evaluate_model()
    
    Returns:
    - Dictionary containing the best model's metrics
    """
    print("\n" + "="*70)
    print("BEST MODEL SELECTION")
    print("="*70)
    
    # Find the model with highest accuracy
    best_model = max(metrics_list, key=lambda x: x['accuracy'])
    
    print(f"\n🏆 Recommended Model: {best_model['model_name']}")
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:  {best_model['accuracy']:.4f}")
    print(f"  Precision: {best_model['precision']:.4f}")
    print(f"  Recall:    {best_model['recall']:.4f}")
    print(f"  F1-Score:  {best_model['f1_score']:.4f}")
    
    # Show comparison with other models
    print(f"\nComparison with other models:")
    for metrics in metrics_list:
        if metrics['model_name'] != best_model['model_name']:
            accuracy_diff = best_model['accuracy'] - metrics['accuracy']
            print(f"  {metrics['model_name']}: "
                  f"{metrics['accuracy']:.4f} "
                  f"({accuracy_diff:+.4f} difference)")
    
    print("\n" + "="*70 + "\n")
    
    return best_model
