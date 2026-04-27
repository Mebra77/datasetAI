from flask import Flask, render_template, request, jsonify
import pandas as pd
from diabetes_prediction_fixed import DiabetesPredictionModel
import json

app = Flask(__name__)

# Initialize and train the model
model = DiabetesPredictionModel()

def train_model():
    """Train the model with the dataset"""
    print("Training diabetes prediction model...")
    file_path = r"c:\Users\Student\Downloads\archive\Dataset of Diabetes .csv"
    X, y = model.load_and_preprocess_data(file_path)
    X_train, X_test, y_train, y_test, accuracy = model.train_model(X, y)
    print(f"Model trained successfully with {accuracy:.2%} accuracy!")
    return accuracy

# Train model at startup
accuracy = train_model()

@app.route('/')
def home():
    return render_template('index.html', accuracy=accuracy)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get patient data from form
        patient_data = {
            'Gender': request.form['gender'],
            'AGE': float(request.form['age']),
            'Urea': float(request.form['urea']),
            'Cr': float(request.form['cr']),
            'HbA1c': float(request.form['hba1c']),
            'Chol': float(request.form['chol']),
            'TG': float(request.form['tg']),
            'HDL': float(request.form['hdl']),
            'LDL': float(request.form['ldl']),
            'VLDL': float(request.form['vldl']),
            'BMI': float(request.form['bmi'])
        }
        
        # Make prediction
        result = model.predict_diabetes_risk(patient_data)
        
        # Convert numpy types to regular Python types for JSON serialization
        result_serializable = {
            'prediction': result['prediction'],
            'risk_level': result['risk_level'],
            'confidence': float(result['confidence']),
            'probabilities': {k: float(v) for k, v in result['probabilities'].items()}
        }
        
        return jsonify(result_serializable)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
