#!/usr/bin/env python3
"""
Quick Model Training - No Visualizations, No GUI
Simple script to train Logistic Regression model for web app
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Quick Rainfall Prediction Model Training")
    print("="*50)
    
    # Load data
    print("Loading dataset...")
    df = pd.read_csv('final_rainfall.csv')
    print(f"Dataset shape: {df.shape}")
    
    # Preprocess
    print("Preprocessing...")
    df = df.dropna()
    
    # Encode target
    le = LabelEncoder()
    df['rainfall_encoded'] = le.fit_transform(df['rainfall'])
    
    # Features
    feature_columns = ['day', 'pressure', 'maxtemp', 'temparature', 'mintemp', 
                      'dewpoint', 'humidity', 'cloud', 'sunshine', 'winddirection', 'windspeed']
    X = df[feature_columns]
    y = df['rainfall_encoded']
    
    print(f"Features: {len(feature_columns)}")
    print(f"Samples: {len(X)}")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train model
    print("Training Logistic Regression...")
    model = LogisticRegression(random_state=42, max_iter=1000, C=0.1)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    # Save models
    print("\nSaving models...")
    joblib.dump(model, 'logistic_regression_rainfall_model.pkl')
    joblib.dump(scaler, 'rainfall_scaler.pkl')
    joblib.dump(le, 'rainfall_label_encoder.pkl')
    joblib.dump(feature_columns, 'feature_columns.pkl')
    
    print("Model files saved:")
    print("- logistic_regression_rainfall_model.pkl")
    print("- rainfall_scaler.pkl")
    print("- rainfall_label_encoder.pkl")
    print("- feature_columns.pkl")
    
    # Test prediction
    print("\nTesting prediction...")
    sample_features = X_test[0:1]
    prediction = model.predict(sample_features)[0]
    prediction_proba = model.predict_proba(sample_features)[0]
    actual = y_test.iloc[0] if hasattr(y_test, 'iloc') else y_test[0]
    
    print(f"Sample prediction:")
    print(f"Actual: {le.inverse_transform([actual])[0]}")
    print(f"Predicted: {le.inverse_transform([prediction])[0]}")
    print(f"Probabilities: No={prediction_proba[0]:.3f}, Yes={prediction_proba[1]:.3f}")
    
    print("\nTraining completed successfully!")
    print("Ready to run the web application with: python app.py")

if __name__ == "__main__":
    main()
