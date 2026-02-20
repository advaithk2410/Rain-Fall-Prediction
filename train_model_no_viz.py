#!/usr/bin/env python3
"""
Rainfall Prediction Model Training - No Visualizations
Simple training script focused on building the model quickly
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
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
    """Train Logistic Regression with basic hyperparameter tuning"""
    print("\nTraining Logistic Regression model...")
    
    # Simplified hyperparameter grid for faster training
    param_grid = {
        'C': [0.1, 1, 10],
        'penalty': ['l2'],
        'solver': ['liblinear']
    }
    
    # Initialize base model
    base_model = LogisticRegression(random_state=42, max_iter=1000)
    
    # Perform grid search
    print("Performing hyperparameter tuning...")
    grid_search = GridSearchCV(
        base_model, 
        param_grid, 
        cv=3,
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

def evaluate_model(model, X_test, y_test, y_pred, le, feature_columns):
    """Evaluate the trained model"""
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    # Feature importance (coefficients)
    coefficients = model.coef_[0]
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'coefficient': coefficients,
        'abs_coefficient': np.abs(coefficients)
    }).sort_values('abs_coefficient', ascending=False)
    
    print(f"\nTop 10 Most Important Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    return feature_importance

def main():
    """Main function to run the complete pipeline"""
    print("Starting Rainfall Prediction Model Training (No Visualizations)")
    print("="*65)
    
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
    
    # Train model
    model, y_pred, y_pred_proba, best_params = train_logistic_regression(
        X_train, X_test, y_train, y_test
    )
    
    # Evaluate model
    feature_importance = evaluate_model(
        model, X_test, y_test, y_pred, le, feature_columns
    )
    
    # Save model and preprocessing objects
    joblib.dump(model, 'logistic_regression_rainfall_model.pkl')
    joblib.dump(scaler, 'rainfall_scaler.pkl')
    joblib.dump(le, 'rainfall_label_encoder.pkl')
    
    # Save feature columns for the web app
    joblib.dump(feature_columns, 'feature_columns.pkl')
    
    print(f"\nModel and preprocessing objects saved:")
    print("- logistic_regression_rainfall_model.pkl")
    print("- rainfall_scaler.pkl")
    print("- rainfall_label_encoder.pkl")
    print("- feature_columns.pkl")
    
    # Test the saved model
    print("\nTesting saved model...")
    loaded_model = joblib.load('logistic_regression_rainfall_model.pkl')
    loaded_scaler = joblib.load('rainfall_scaler.pkl')
    loaded_le = joblib.load('rainfall_label_encoder.pkl')
    
    # Make a sample prediction
    sample_idx = 0
    sample_features = X_test[sample_idx:sample_idx+1]
    actual_label = y_test.iloc[sample_idx] if hasattr(y_test, 'iloc') else y_test[sample_idx]
    
    prediction = loaded_model.predict(sample_features)[0]
    prediction_proba = loaded_model.predict_proba(sample_features)[0]
    
    print(f"\nSample prediction test:")
    print(f"Actual: {loaded_le.inverse_transform([actual_label])[0]}")
    print(f"Predicted: {loaded_le.inverse_transform([prediction])[0]}")
    print(f"Confidence: No={prediction_proba[0]:.3f}, Yes={prediction_proba[1]:.3f}")
    
    print(f"\nBest hyperparameters: {best_params}")
    print("\nModel training completed successfully!")
    print("Ready to build web frontend!")
    
    return model, scaler, le, feature_importance

if __name__ == "__main__":
    model, scaler, le, feature_importance = main()
