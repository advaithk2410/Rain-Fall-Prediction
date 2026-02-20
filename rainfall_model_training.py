#!/usr/bin/env python3
"""
Rainfall Prediction Model Training Script
Uses the final_rainfall.csv dataset to train and evaluate multiple machine learning models
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier  # Only for feature importance visualization
from imblearn.over_sampling import RandomOverSampler
import warnings
warnings.filterwarnings('ignore')

def load_and_explore_data(file_path):
    """Load and explore the rainfall dataset"""
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    
    print(f"Dataset shape: {df.shape}")
    print("\nDataset info:")
    print(df.info())
    
    print("\nFirst few rows:")
    print(df.head())
    
    print("\nDataset description:")
    print(df.describe())
    
    print("\nMissing values:")
    print(df.isnull().sum())
    
    print("\nTarget variable distribution:")
    print(df['rainfall'].value_counts())
    
    return df

def preprocess_data(df):
    """Preprocess the data for machine learning"""
    print("\nPreprocessing data...")
    
    # Create a copy to avoid modifying original data
    df_processed = df.copy()
    
    # Handle missing values if any
    df_processed = df_processed.dropna()
    
    # Encode target variable
    le = LabelEncoder()
    df_processed['rainfall_encoded'] = le.fit_transform(df_processed['rainfall'])
    
    # Select features (excluding target variables)
    feature_columns = [col for col in df_processed.columns if col not in ['rainfall', 'rainfall_encoded']]
    X = df_processed[feature_columns]
    y = df_processed['rainfall_encoded']
    
    print(f"Features: {feature_columns}")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    return X, y, le

def visualize_data(df, X, y):
    """Create visualizations for data exploration"""
    print("\nCreating visualizations...")
    
    # Set up the plotting style
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Target distribution
    axes[0, 0].pie(df['rainfall'].value_counts().values, 
                   labels=df['rainfall'].value_counts().index, 
                   autopct='%1.1f%%')
    axes[0, 0].set_title('Rainfall Distribution')
    
    # Correlation heatmap
    correlation_matrix = X.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0, 1])
    axes[0, 1].set_title('Feature Correlation Heatmap')
    
    # Feature importance using Random Forest
    rf_temp = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_temp.fit(X, y)
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf_temp.feature_importances_
    }).sort_values('importance', ascending=False)
    
    axes[1, 0].barh(feature_importance['feature'], feature_importance['importance'])
    axes[1, 0].set_title('Feature Importance (Random Forest)')
    axes[1, 0].set_xlabel('Importance')
    
    # Box plot for a key feature
    if 'humidity' in X.columns:
        df_viz = df.copy()
        df_viz['humidity'].hist(bins=30, ax=axes[1, 1])
        axes[1, 1].set_title('Humidity Distribution')
        axes[1, 1].set_xlabel('Humidity')
        axes[1, 1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('rainfall_data_exploration.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return feature_importance

def train_logistic_regression_model(X_train, X_test, y_train, y_test):
    """Train and evaluate Logistic Regression model with hyperparameter tuning"""
    print("\nTraining Logistic Regression model...")

    # Define hyperparameter grid for tuning
    param_grid = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear', 'saga']
    }

    # Initialize base model
    base_model = LogisticRegression(random_state=42, max_iter=1000)

    # Perform grid search with cross-validation
    print("Performing hyperparameter tuning...")
    grid_search = GridSearchCV(
        base_model,
        param_grid,
        cv=5,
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

    # Make predictions with the best model
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    # Cross-validation score with best model
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='accuracy')

    results = {
        'model': best_model,
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'best_params': grid_search.best_params_,
        'grid_search': grid_search
    }

    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"ROC AUC Score: {roc_auc:.4f}")
    print(f"CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    return results

def evaluate_logistic_regression(results, X_test, y_test, le):
    """Evaluate Logistic Regression model performance"""
    print("\n" + "="*60)
    print("LOGISTIC REGRESSION MODEL EVALUATION RESULTS")
    print("="*60)

    model_result = results

    print(f"\nModel Performance:")
    print(f"Test Accuracy: {model_result['accuracy']:.4f}")
    print(f"ROC AUC Score: {model_result['roc_auc']:.4f}")
    print(f"Cross-validation Score: {model_result['cv_mean']:.4f} (+/- {model_result['cv_std'] * 2:.4f})")
    print(f"Best Parameters: {model_result['best_params']}")

    # Detailed classification report
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, model_result['predictions'],
                              target_names=le.classes_))

    # Confusion Matrix
    cm = confusion_matrix(y_test, model_result['predictions'])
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
    fpr, tpr, _ = roc_curve(y_test, model_result['probabilities'])
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {model_result["roc_auc"]:.4f})')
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
    feature_names = ['day', 'pressure', 'maxtemp', 'temparature', 'mintemp',
                    'dewpoint', 'humidity', 'cloud', 'sunshine', 'winddirection', 'windspeed']

    coefficients = model_result['model'].coef_[0]
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'coefficient': coefficients,
        'abs_coefficient': np.abs(coefficients)
    }).sort_values('abs_coefficient', ascending=False)

    print(f"\nFeature Importance (Coefficients):")
    print(feature_importance.to_string(index=False))

    # Plot feature importance
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance['feature'], feature_importance['coefficient'])
    plt.title('Logistic Regression Feature Coefficients')
    plt.xlabel('Coefficient Value')
    plt.tight_layout()
    plt.savefig('logistic_regression_coefficients.png', dpi=300, bbox_inches='tight')
    plt.show()

    return model_result

def main():
    """Main function to run the complete pipeline"""
    print("Starting Rainfall Prediction with Logistic Regression")
    print("="*60)

    # Load and explore data
    df = load_and_explore_data('final_rainfall.csv')

    # Preprocess data
    X, y, le = preprocess_data(df)

    # Create visualizations
    feature_importance = visualize_data(df, X, y)

    # Scale features (important for Logistic Regression)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")

    # Check class balance
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"Training set class distribution: {dict(zip(unique, counts))}")

    # Handle class imbalance if needed (optional for this balanced dataset)
    ros = RandomOverSampler(random_state=42)
    X_train_balanced, y_train_balanced = ros.fit_resample(X_train, y_train)

    print(f"Balanced training set size: {X_train_balanced.shape[0]}")
    unique_balanced, counts_balanced = np.unique(y_train_balanced, return_counts=True)
    print(f"Balanced training set class distribution: {dict(zip(unique_balanced, counts_balanced))}")

    # Train Logistic Regression model
    results = train_logistic_regression_model(X_train_balanced, X_test, y_train_balanced, y_test)

    # Evaluate model
    model_result = evaluate_logistic_regression(results, X_test, y_test, le)

    # Save the model and preprocessing objects
    import joblib
    joblib.dump(model_result['model'], 'logistic_regression_rainfall_model.pkl')
    joblib.dump(scaler, 'rainfall_scaler.pkl')
    joblib.dump(le, 'rainfall_label_encoder.pkl')

    print(f"\nLogistic Regression model saved as: logistic_regression_rainfall_model.pkl")
    print("Scaler saved as: rainfall_scaler.pkl")
    print("Label encoder saved as: rainfall_label_encoder.pkl")

    # Create a simple prediction function example
    print("\n" + "="*60)
    print("EXAMPLE PREDICTION")
    print("="*60)

    # Take a sample from test set for demonstration
    sample_idx = 0
    sample_features = X_test[sample_idx:sample_idx+1]
    actual_label = y_test.iloc[sample_idx] if hasattr(y_test, 'iloc') else y_test[sample_idx]

    prediction = model_result['model'].predict(sample_features)[0]
    prediction_proba = model_result['model'].predict_proba(sample_features)[0]

    print(f"Sample prediction:")
    print(f"Actual: {le.inverse_transform([actual_label])[0]}")
    print(f"Predicted: {le.inverse_transform([prediction])[0]}")
    print(f"Prediction probabilities: No={prediction_proba[0]:.4f}, Yes={prediction_proba[1]:.4f}")

    print("\nTraining pipeline completed successfully!")

if __name__ == "__main__":
    main()
