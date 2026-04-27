import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class DiabetesPredictionModel:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = []
        
    def load_and_preprocess_data(self, file_path):
        """Load and preprocess the diabetes dataset"""
        print("Loading dataset...")
        df = pd.read_csv(file_path)
        
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"First few rows:\n{df.head()}")
        
        # Check for missing values
        print(f"Missing values:\n{df.isnull().sum()}")
        
        # Drop unnecessary columns
        columns_to_drop = ['ID', 'No_Pation']
        df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
        
        # Encode categorical variables
        if 'Gender' in df.columns:
            df['Gender'] = self.label_encoder.fit_transform(df['Gender'])
        
        # Features and target
        self.feature_columns = [col for col in df.columns if col != 'CLASS']
        X = df[self.feature_columns]
        y = df['CLASS']
        
        print(f"Features: {self.feature_columns}")
        print(f"Target distribution:\n{y.value_counts()}")
        
        return X, y
    
    def train_model(self, X, y):
        """Train the diabetes prediction model"""
        print("\nTraining model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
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
        
        risk_level = "High" if prediction == 'Y' else "Low"
        confidence = max(probability) * 100
        
        return {
            'prediction': prediction,
            'risk_level': risk_level,
            'confidence': confidence,
            'probabilities': {
                'No_Diabetes': probability[0] * 100,
                'Diabetes': probability[1] * 100
            }
        }
    
    def visualize_results(self, X_test, y_test):
        """Create visualizations of model performance"""
        plt.figure(figsize=(15, 10))
        
        # Feature importance plot
        plt.subplot(2, 2, 1)
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=True)
        
        plt.barh(feature_importance['feature'], feature_importance['importance'])
        plt.title('Feature Importance')
        plt.xlabel('Importance')
        
        # Confusion Matrix Heatmap
        plt.subplot(2, 2, 2)
        y_pred = self.model.predict(self.scaler.transform(X_test))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Diabetes', 'Diabetes'],
                   yticklabels=['No Diabetes', 'Diabetes'])
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        
        # Distribution of key features
        plt.subplot(2, 2, 3)
        if 'HbA1c' in self.feature_columns:
            plt.hist(X_test['HbA1c'], bins=20, alpha=0.7)
            plt.title('HbA1c Distribution')
            plt.xlabel('HbA1c Level')
            plt.ylabel('Frequency')
        
        # Age distribution
        plt.subplot(2, 2, 4)
        if 'AGE' in self.feature_columns:
            plt.hist(X_test['AGE'], bins=20, alpha=0.7, color='orange')
            plt.title('Age Distribution')
            plt.xlabel('Age')
            plt.ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('diabetes_model_analysis.png')
        plt.show()
        
        print("Visualization saved as 'diabetes_model_analysis.png'")

def main():
    # Initialize model
    model = DiabetesPredictionModel()
    
    # Load and preprocess data
    file_path = r"c:\Users\Student\Downloads\archive\Dataset of Diabetes .csv"
    X, y = model.load_and_preprocess_data(file_path)
    
    # Train model
    X_train, X_test, y_train, y_test, accuracy = model.train_model(X, y)
    
    # Visualize results
    model.visualize_results(X_test, y_test)
    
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
    print(f"Probabilities - No Diabetes: {result['probabilities']['No_Diabetes']:.1f}%, Diabetes: {result['probabilities']['Diabetes']:.1f}%")
    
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
    print(f"Probabilities - No Diabetes: {result['probabilities']['No_Diabetes']:.1f}%, Diabetes: {result['probabilities']['Diabetes']:.1f}%")

if __name__ == "__main__":
    main()
