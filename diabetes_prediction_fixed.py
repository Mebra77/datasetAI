import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

class DiabetesPredictionModel:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.target_encoder = LabelEncoder()
        self.feature_columns = []
        
    def load_and_preprocess_data(self, file_path):
        """Load and preprocess the diabetes dataset"""
        print("Loading dataset...")
        df = pd.read_csv(file_path)
        
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Check for missing values
        print(f"Missing values:\n{df.isnull().sum()}")
        
        # Drop unnecessary columns
        columns_to_drop = ['ID', 'No_Pation']
        df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
        
        # Clean the CLASS column - remove extra spaces
        if 'CLASS' in df.columns:
            df['CLASS'] = df['CLASS'].str.strip()
            print(f"Target distribution after cleaning:\n{df['CLASS'].value_counts()}")
        
        # Encode categorical variables
        if 'Gender' in df.columns:
            df['Gender'] = self.label_encoder.fit_transform(df['Gender'])
        
        # Features and target
        self.feature_columns = [col for col in df.columns if col != 'CLASS']
        X = df[self.feature_columns]
        y = df['CLASS']
        
        print(f"Features: {self.feature_columns}")
        
        return X, y
    
    def train_model(self, X, y):
        """Train the diabetes prediction model"""
        print("\nTraining model...")
        
        # Filter out classes with very few samples
        class_counts = y.value_counts()
        valid_classes = class_counts[class_counts >= 2].index
        X_filtered = X[y.isin(valid_classes)]
        y_filtered = y[y.isin(valid_classes)]
        
        print(f"Filtered dataset shape: {X_filtered.shape}")
        print(f"Filtered target distribution:\n{y_filtered.value_counts()}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_filtered, y_filtered, test_size=0.2, random_state=42, stratify=y_filtered
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test_scaled)
        
        # Evaluate model
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Model Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nFeature Importance:")
        print(feature_importance)
        
        return X_train, X_test, y_train, y_test, accuracy
    
    def predict_diabetes_risk(self, patient_data):
        """Predict diabetes risk for new patients"""
        # Ensure data has correct columns
        patient_df = pd.DataFrame([patient_data])
        
        # Encode gender if present
        if 'Gender' in patient_df.columns:
            patient_df['Gender'] = self.label_encoder.transform(patient_df['Gender'])
        
        # Scale features
        patient_scaled = self.scaler.transform(patient_df[self.feature_columns])
        
        # Make prediction
        prediction = self.model.predict(patient_scaled)[0]
        probability = self.model.predict_proba(patient_scaled)[0]
        
        # Get class labels
        classes = self.model.classes_
        prob_dict = dict(zip(classes, probability))
        
        risk_level = "High" if prediction == 'Y' else "Low"
        confidence = max(probability) * 100
        
        return {
            'prediction': prediction,
            'risk_level': risk_level,
            'confidence': confidence,
            'probabilities': {k: v * 100 for k, v in prob_dict.items()}
        }

def main():
    # Initialize model
    model = DiabetesPredictionModel()
    
    # Load and preprocess data
    file_path = r"c:\Users\Student\Downloads\archive\Dataset of Diabetes .csv"
    X, y = model.load_and_preprocess_data(file_path)
    
    # Train model
    X_train, X_test, y_train, y_test, accuracy = model.train_model(X, y)
    
    # Example predictions
    print("\n" + "="*50)
    print("EXAMPLE PREDICTIONS")
    print("="*50)
    
    # High risk patient example
    high_risk_patient = {
        'Gender': 'M',
        'AGE': 55,
        'Urea': 6.5,
        'Cr': 90,
        'HbA1c': 7.2,
        'Chol': 5.8,
        'TG': 2.1,
        'HDL': 0.9,
        'LDL': 3.8,
        'VLDL': 0.8,
        'BMI': 28
    }
    
    result = model.predict_diabetes_risk(high_risk_patient)
    print(f"\nHigh Risk Patient:")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Confidence: {result['confidence']:.2f}%")
    print(f"Probabilities: {result['probabilities']}")
    
    # Low risk patient example
    low_risk_patient = {
        'Gender': 'F',
        'AGE': 35,
        'Urea': 4.2,
        'Cr': 45,
        'HbA1c': 4.8,
        'Chol': 4.1,
        'TG': 1.0,
        'HDL': 1.8,
        'LDL': 2.1,
        'VLDL': 0.4,
        'BMI': 22
    }
    
    result = model.predict_diabetes_risk(low_risk_patient)
    print(f"\nLow Risk Patient:")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Confidence: {result['confidence']:.2f}%")
    print(f"Probabilities: {result['probabilities']}")

if __name__ == "__main__":
    main()
