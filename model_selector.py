import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import warnings
warnings.filterwarnings('ignore')

class ModelSelector:
    def __init__(self):
        self.models = {
            '1': {
                'name': 'Random Forest',
                'model': RandomForestClassifier(n_estimators=100, random_state=42),
                'description': 'Ensemble of decision trees - Best performer (99.5% accuracy)'
            },
            '2': {
                'name': 'Gradient Boosting',
                'model': GradientBoostingClassifier(n_estimators=100, random_state=42),
                'description': 'Sequential ensemble building - Good for complex patterns'
            },
            '3': {
                'name': 'Support Vector Machine',
                'model': SVC(probability=True, random_state=42),
                'description': 'Margin-based classifier - Works well with scaled data'
            },
            '4': {
                'name': 'Logistic Regression',
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'description': 'Linear classifier - Interpretable and fast'
            },
            '5': {
                'name': 'K-Nearest Neighbors',
                'model': KNeighborsClassifier(n_neighbors=5),
                'description': 'Instance-based learning - Simple and intuitive'
            },
            '6': {
                'name': 'Decision Tree',
                'model': DecisionTreeClassifier(random_state=42),
                'description': 'Single decision tree - Highly interpretable'
            }
        }
        
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = []
        self.current_model = None
        self.current_model_name = None
        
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
    
    def display_models(self):
        """Display available models"""
        print("\n" + "="*80)
        print("AVAILABLE MACHINE LEARNING MODELS")
        print("="*80)
        
        for key, model_info in self.models.items():
            print(f"{key}. {model_info['name']}")
            print(f"   {model_info['description']}")
            print()
    
    def select_model(self):
        """Let user select a model"""
        self.display_models()
        
        while True:
            try:
                choice = input("Select a model (1-6): ").strip()
                if choice in self.models:
                    self.current_model = self.models[choice]['model']
                    self.current_model_name = self.models[choice]['name']
                    print(f"\n✅ Selected: {self.current_model_name}")
                    return True
                else:
                    print("Please enter a number between 1 and 6")
            except KeyboardInterrupt:
                print("\nExiting...")
                return False
    
    def train_model(self, X, y):
        """Train the selected model"""
        if not self.current_model:
            print("No model selected!")
            return None
            
        print(f"\nTraining {self.current_model_name} model...")
        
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
        self.current_model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = self.current_model.predict(X_test_scaled)
        
        # Evaluate model
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n{self.current_model_name} Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # Feature importance (if available)
        if hasattr(self.current_model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': self.current_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\nFeature Importance:")
            print(feature_importance)
        
        return X_train, X_test, y_train, y_test, accuracy
    
    def predict_diabetes_risk(self, patient_data):
        """Predict diabetes risk for new patients"""
        if not self.current_model:
            print("No model trained!")
            return None
            
        # Ensure data has correct columns
        patient_df = pd.DataFrame([patient_data])
        
        # Encode gender if present
        if 'Gender' in patient_df.columns:
            patient_df['Gender'] = self.label_encoder.transform(patient_df['Gender'])
        
        # Scale features
        patient_scaled = self.scaler.transform(patient_df[self.feature_columns])
        
        # Make prediction
        prediction = self.current_model.predict(patient_scaled)[0]
        probability = self.current_model.predict_proba(patient_scaled)[0]
        
        # Get class labels
        classes = self.current_model.classes_
        prob_dict = dict(zip(classes, probability))
        
        risk_level = "High" if prediction == 'Y' else "Low"
        confidence = max(probability) * 100
        
        return {
            'model_used': self.current_model_name,
            'prediction': prediction,
            'risk_level': risk_level,
            'confidence': confidence,
            'probabilities': {k: v * 100 for k, v in prob_dict.items()}
        }
    
    def compare_models(self, X, y):
        """Compare all models performance"""
        print("\n" + "="*80)
        print("COMPARING ALL MODELS")
        print("="*80)
        
        # Filter and split data once
        class_counts = y.value_counts()
        valid_classes = class_counts[class_counts >= 2].index
        X_filtered = X[y.isin(valid_classes)]
        y_filtered = y[y.isin(valid_classes)]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_filtered, y_filtered, test_size=0.2, random_state=42, stratify=y_filtered
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        results = []
        
        for key, model_info in self.models.items():
            print(f"\nTraining {model_info['name']}...")
            
            model = model_info['model']
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            
            results.append({
                'Model': model_info['name'],
                'Accuracy': accuracy,
                'Key_Features': self.get_top_features(model) if hasattr(model, 'feature_importances_') else 'N/A'
            })
            
            print(f"Accuracy: {accuracy:.4f}")
        
        # Display comparison table
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('Accuracy', ascending=False)
        
        print("\n" + "="*80)
        print("MODEL COMPARISON RESULTS")
        print("="*80)
        print(results_df.to_string(index=False, float_format='%.4f'))
        
        return results_df
    
    def get_top_features(self, model, top_n=3):
        """Get top N features for a model"""
        if not hasattr(model, 'feature_importances_'):
            return 'N/A'
            
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        top_features = feature_importance.head(top_n)['feature'].tolist()
        return ', '.join(top_features)

def main():
    selector = ModelSelector()
    
    # Load data
    file_path = r"c:\Users\Student\Downloads\archive\Dataset of Diabetes .csv"
    X, y = selector.load_and_preprocess_data(file_path)
    
    while True:
        print("\n" + "="*80)
        print("DIABETES PREDICTION MODEL SELECTOR")
        print("="*80)
        print("1. Select and train a specific model")
        print("2. Compare all models")
        print("3. Make predictions with current model")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            if selector.select_model():
                selector.train_model(X, y)
                
        elif choice == '2':
            selector.compare_models(X, y)
            
        elif choice == '3':
            if not selector.current_model:
                print("No model selected! Please select and train a model first.")
                continue
                
            print("\n" + "="*50)
            print("MAKE PREDICTION")
            print("="*50)
            
            # Example predictions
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
            
            print("\nHigh Risk Patient Prediction:")
            result = selector.predict_diabetes_risk(high_risk_patient)
            print(f"Model: {result['model_used']}")
            print(f"Risk Level: {result['risk_level']}")
            print(f"Confidence: {result['confidence']:.2f}%")
            print(f"Probabilities: {result['probabilities']}")
            
            print("\nLow Risk Patient Prediction:")
            result = selector.predict_diabetes_risk(low_risk_patient)
            print(f"Model: {result['model_used']}")
            print(f"Risk Level: {result['risk_level']}")
            print(f"Confidence: {result['confidence']:.2f}%")
            print(f"Probabilities: {result['probabilities']}")
            
        elif choice == '4':
            print("Exiting...")
            break
            
        else:
            print("Please enter a valid choice (1-4)")

if __name__ == "__main__":
    main()
