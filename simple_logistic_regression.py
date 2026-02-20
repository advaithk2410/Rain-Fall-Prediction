#!/usr/bin/env python3
"""
Simple Logistic Regression Model Training for Rainfall Prediction
Focused approach without heavy visualizations for faster execution
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import RandomOverSampler
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(file_path):
    """Load and preprocess the rainfall dataset"""
    print("Loading and preprocessing dataset...")
    df = pd.read_csv(file_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Target distribution:\n{df['rainfall'].value_counts()}")
    
    # Handle missing values if any
    df = df.dropna()
    
    # Encode target variable
    le = LabelEncoder()
    df['rainfall_encoded'] = le.fit_transform(df['rainfall'])
    
    # Select features (excluding target variables)
    feature_columns = [col for col in df.columns if col not in ['rainfall', 'rainfall_encoded']]
    X = df[feature_columns]
    y = df['rainfall_encoded']
    
    print(f"Features: {feature_columns}")
    print(f"Feature matrix shape: {X.shape}")
    
    return X, y, le, feature_columns

def train_logistic_regression(X_train, X_test, y_train, y_test):
    """Train Logistic Regression with hyperparameter tuning"""
    print("\nTraining Logistic Regression model...")
    
    # Define hyperparameter grid
    param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear']
    }
    
    # Initialize base model
    base_model = LogisticRegression(random_state=42, max_iter=1000)
    
    # Perform grid search
    print("Performing hyperparameter tuning...")
    grid_search = GridSearchCV(
        base_model, 
        param_grid, 
        cv=3,  # Reduced CV folds for faster execution
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    # Fit the grid search
    grid_search.fit(X_train, y_train)
    
    # Get the best model
    best_model = grid_search.best_estimator_
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    
    # Make predictions
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"ROC AUC Score: {roc_auc:.4f}")
    
    return best_model, y_pred, y_pred_proba, grid_search.best_params_

def evaluate_model(model, X_test, y_test, y_pred, y_pred_proba, le, feature_columns):
    """Evaluate the trained model"""
    print("\n" + "="*60)
    print("MODEL EVALUATION RESULTS")
    print("="*60)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 5))
    
    # Subplot 1: Confusion Matrix
    plt.subplot(1, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title('Confusion Matrix - Logistic Regression')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    # Subplot 2: ROC Curve
    plt.subplot(1, 2, 2)
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Logistic Regression')
    plt.legend(loc="lower right")
    
    plt.tight_layout()
    plt.savefig('logistic_regression_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Feature importance (coefficients)
    coefficients = model.coef_[0]
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'coefficient': coefficients,
        'abs_coefficient': np.abs(coefficients)
    }).sort_values('abs_coefficient', ascending=False)
    
    print(f"\nTop 10 Most Important Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    # Plot top features
    plt.figure(figsize=(10, 6))
    top_features = feature_importance.head(10)
    plt.barh(top_features['feature'], top_features['coefficient'])
    plt.title('Top 10 Feature Coefficients - Logistic Regression')
    plt.xlabel('Coefficient Value')
    plt.tight_layout()
    plt.savefig('feature_coefficients.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return feature_importance

def make_sample_predictions(model, scaler, le, X_test, y_test):
    """Make sample predictions to demonstrate model usage"""
    print("\n" + "="*60)
    print("SAMPLE PREDICTIONS")
    print("="*60)
    
    # Take 5 random samples from test set
    sample_indices = np.random.choice(len(X_test), 5, replace=False)
    
    for i, idx in enumerate(sample_indices):
        sample_features = X_test[idx:idx+1]
        actual_label = y_test.iloc[idx] if hasattr(y_test, 'iloc') else y_test[idx]
        
        prediction = model.predict(sample_features)[0]
        prediction_proba = model.predict_proba(sample_features)[0]
        
        print(f"\nSample {i+1}:")
        print(f"  Actual: {le.inverse_transform([actual_label])[0]}")
        print(f"  Predicted: {le.inverse_transform([prediction])[0]}")
        print(f"  Confidence: No={prediction_proba[0]:.3f}, Yes={prediction_proba[1]:.3f}")

def main():
    """Main function to run the complete pipeline"""
    print("Starting Simple Logistic Regression Training for Rainfall Prediction")
    print("="*70)
    
    # Load and preprocess data
    X, y, le, feature_columns = load_and_preprocess_data('final_rainfall.csv')
    
    # Scale features (important for Logistic Regression)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nData split:")
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Check if we need to balance classes
    unique, counts = np.unique(y_train, return_counts=True)
    class_distribution = dict(zip(unique, counts))
    print(f"Training set class distribution: {class_distribution}")
    
    # Apply oversampling if classes are imbalanced
    if abs(counts[0] - counts[1]) / min(counts) > 0.1:  # If imbalance > 10%
        print("Applying oversampling to balance classes...")
        ros = RandomOverSampler(random_state=42)
        X_train, y_train = ros.fit_resample(X_train, y_train)
        unique_balanced, counts_balanced = np.unique(y_train, return_counts=True)
        print(f"Balanced training set size: {X_train.shape[0]}")
        print(f"Balanced class distribution: {dict(zip(unique_balanced, counts_balanced))}")
    
    # Train model
    model, y_pred, y_pred_proba, best_params = train_logistic_regression(
        X_train, X_test, y_train, y_test
    )
    
    # Evaluate model
    feature_importance = evaluate_model(
        model, X_test, y_test, y_pred, y_pred_proba, le, feature_columns
    )
    
    # Save model and preprocessing objects
    joblib.dump(model, 'logistic_regression_rainfall_model.pkl')
    joblib.dump(scaler, 'rainfall_scaler.pkl')
    joblib.dump(le, 'rainfall_label_encoder.pkl')
    
    print(f"\nModel and preprocessing objects saved:")
    print("- logistic_regression_rainfall_model.pkl")
    print("- rainfall_scaler.pkl")
    print("- rainfall_label_encoder.pkl")
    
    # Make sample predictions
    make_sample_predictions(model, scaler, le, X_test, y_test)
    
    print(f"\nBest hyperparameters: {best_params}")
    print("\nTraining completed successfully!")
    
    return model, scaler, le, feature_importance

if __name__ == "__main__":
    model, scaler, le, feature_importance = main()
