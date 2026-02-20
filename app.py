#!/usr/bin/env python3
"""
Flask Web Application for Rainfall Prediction
Uses the trained Logistic Regression model to predict rainfall
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os
from datetime import datetime

app = Flask(__name__)

# Global variables to store loaded models
model = None
scaler = None
label_encoder = None
feature_columns = None

def load_models():
    """Load the trained models and preprocessing objects"""
    global model, scaler, label_encoder, feature_columns
    
    try:
        model = joblib.load('logistic_regression_rainfall_model.pkl')
        scaler = joblib.load('rainfall_scaler.pkl')
        label_encoder = joblib.load('rainfall_label_encoder.pkl')
        
        # Try to load feature columns, if not available, use default
        try:
            feature_columns = joblib.load('feature_columns.pkl')
        except:
            feature_columns = ['day', 'pressure', 'maxtemp', 'temparature', 'mintemp', 
                             'dewpoint', 'humidity', 'cloud', 'sunshine', 'winddirection', 'windspeed']
        
        print("Models loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def get_feature_info():
    """Get information about features for the form"""
    feature_info = {
        'day': {'label': 'Day of Month', 'min': 1, 'max': 31, 'step': 1, 'default': 15},
        'pressure': {'label': 'Atmospheric Pressure (hPa)', 'min': 990, 'max': 1040, 'step': 0.1, 'default': 1013.2},
        'maxtemp': {'label': 'Maximum Temperature (°C)', 'min': 5, 'max': 40, 'step': 0.1, 'default': 25.0},
        'temparature': {'label': 'Average Temperature (°C)', 'min': 0, 'max': 35, 'step': 0.1, 'default': 20.0},
        'mintemp': {'label': 'Minimum Temperature (°C)', 'min': -5, 'max': 30, 'step': 0.1, 'default': 15.0},
        'dewpoint': {'label': 'Dew Point (°C)', 'min': -5, 'max': 30, 'step': 0.1, 'default': 12.0},
        'humidity': {'label': 'Humidity (%)', 'min': 30, 'max': 100, 'step': 1, 'default': 70},
        'cloud': {'label': 'Cloud Cover (%)', 'min': 0, 'max': 100, 'step': 1, 'default': 50},
        'sunshine': {'label': 'Sunshine Hours', 'min': 0, 'max': 12, 'step': 0.1, 'default': 6.0},
        'winddirection': {'label': 'Wind Direction (degrees)', 'min': 0, 'max': 360, 'step': 10, 'default': 180},
        'windspeed': {'label': 'Wind Speed (km/h)', 'min': 0, 'max': 60, 'step': 0.1, 'default': 20.0}
    }
    return feature_info

@app.route('/')
def landing():
    """Simple landing page without theory"""
    return render_template('simple_landing.html')

@app.route('/predict-interface')
def index():
    """Main page with prediction form"""
    if model is None:
        return render_template('error.html',
                             error="Model not loaded. Please ensure the model files are available.")

    feature_info = get_feature_info()
    return render_template('index.html', features=feature_info)

@app.route('/apple-weather')
def apple_weather():
    """Apple Weather app-inspired interface"""
    if model is None:
        return render_template('error.html',
                             error="Model not loaded. Please ensure the model files are available.")

    return render_template('apple_weather.html')

@app.route('/interactive')
def interactive():
    """Interactive interface without theory"""
    if model is None:
        return render_template('error.html',
                             error="Model not loaded. Please ensure the model files are available.")

    return render_template('interactive.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Get form data
        features = []
        feature_values = {}
        
        for feature in feature_columns:
            value = float(request.form.get(feature, 0))
            features.append(value)
            feature_values[feature] = value
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Scale the features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]
        
        # Convert prediction back to original labels
        predicted_label = label_encoder.inverse_transform([prediction])[0]
        
        # Prepare response
        result = {
            'prediction': predicted_label,
            'confidence': {
                'no': float(prediction_proba[0]),
                'yes': float(prediction_proba[1])
            },
            'input_values': feature_values,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/info')
def api_info():
    """API endpoint to get model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    info = {
        'model_type': 'Logistic Regression',
        'features': feature_columns,
        'feature_count': len(feature_columns),
        'classes': label_encoder.classes_.tolist() if label_encoder else ['no', 'yes'],
        'status': 'ready'
    }
    
    return jsonify(info)

@app.route('/api/dataset-stats')
def dataset_stats():
    """API endpoint to get dataset statistics"""
    try:
        # Load dataset to get real statistics
        df = pd.read_csv('final_rainfall.csv')

        stats = {
            'total_records': len(df),
            'features_count': len(df.columns) - 1,  # Excluding target
            'rainfall_distribution': df['rainfall'].value_counts().to_dict(),
            'missing_data_percentage': (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100,
            'date_range': {
                'min_day': int(df['day'].min()),
                'max_day': int(df['day'].max())
            },
            'weather_ranges': {
                'temperature': {
                    'min': float(df['temparature'].min()),
                    'max': float(df['temparature'].max()),
                    'avg': float(df['temparature'].mean())
                },
                'pressure': {
                    'min': float(df['pressure'].min()),
                    'max': float(df['pressure'].max()),
                    'avg': float(df['pressure'].mean())
                },
                'humidity': {
                    'min': int(df['humidity'].min()),
                    'max': int(df['humidity'].max()),
                    'avg': float(df['humidity'].mean())
                }
            }
        }

        return jsonify(stats)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    status = 'healthy' if model is not None else 'unhealthy'
    return jsonify({'status': status})

if __name__ == '__main__':
    print("Starting Rainfall Prediction Web Application...")
    
    # Load models on startup
    if load_models():
        print("All models loaded successfully!")
        print("Starting Flask server...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load models. Please run the training script first.")
        print("Required files:")
        print("- logistic_regression_rainfall_model.pkl")
        print("- rainfall_scaler.pkl") 
        print("- rainfall_label_encoder.pkl")
