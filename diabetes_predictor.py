import pandas as pd
from diabetes_prediction_fixed import DiabetesPredictionModel

class DiabetesPredictorInterface:
    def __init__(self):
        self.model = DiabetesPredictionModel()
        self.is_trained = False
        
    def train_model(self):
        """Train the model with the dataset"""
        print("Training diabetes prediction model...")
        file_path = r"c:\Users\Student\Downloads\archive\Dataset of Diabetes .csv"
        X, y = self.model.load_and_preprocess_data(file_path)
        X_train, X_test, y_train, y_test, accuracy = self.model.train_model(X, y)
        self.is_trained = True
        print(f"Model trained successfully with {accuracy:.2%} accuracy!")
        return accuracy
    
    def get_patient_input(self):
        """Get patient data from user input"""
        print("\n" + "="*60)
        print("DIABETES RISK ASSESSMENT")
        print("="*60)
        print("Please enter the following patient information:")
        
        patient_data = {}
        
        # Gender
        while True:
            gender = input("Gender (M/F): ").strip().upper()
            if gender in ['M', 'F']:
                patient_data['Gender'] = gender
                break
            print("Please enter 'M' for Male or 'F' for Female")
        
        # Age
        while True:
            try:
                age = float(input("Age: "))
                if 0 < age < 120:
                    patient_data['AGE'] = age
                    break
                print("Please enter a valid age between 1 and 120")
            except ValueError:
                print("Please enter a valid number")
        
        # Medical measurements
        measurements = [
            ('Urea', 'Urea level (mmol/L)', 0, 20),
            ('Cr', 'Creatinine level (μmol/L)', 0, 200),
            ('HbA1c', 'HbA1c level (%)', 3, 15),
            ('Chol', 'Cholesterol level (mmol/L)', 2, 10),
            ('TG', 'Triglycerides level (mmol/L)', 0.5, 5),
            ('HDL', 'HDL cholesterol level (mmol/L)', 0.5, 3),
            ('LDL', 'LDL cholesterol level (mmol/L)', 1, 6),
            ('VLDL', 'VLDL cholesterol level (mmol/L)', 0.1, 2),
            ('BMI', 'BMI (kg/m²)', 10, 50)
        ]
        
        for key, label, min_val, max_val in measurements:
            while True:
                try:
                    value = float(input(f"{label}: "))
                    if min_val <= value <= max_val:
                        patient_data[key] = value
                        break
                    print(f"Please enter a value between {min_val} and {max_val}")
                except ValueError:
                    print("Please enter a valid number")
        
        return patient_data
    
    def assess_risk(self, patient_data):
        """Assess diabetes risk for patient"""
        if not self.is_trained:
            print("Model not trained. Training now...")
            self.train_model()
        
        result = self.model.predict_diabetes_risk(patient_data)
        return result
    
    def display_results(self, result, patient_data):
        """Display prediction results"""
        print("\n" + "="*60)
        print("DIABETES RISK ASSESSMENT RESULTS")
        print("="*60)
        
        print(f"\nPatient Profile:")
        print(f"  Gender: {'Male' if patient_data['Gender'] == 'M' else 'Female'}")
        print(f"  Age: {patient_data['AGE']} years")
        print(f"  BMI: {patient_data['BMI']}")
        print(f"  HbA1c: {patient_data['HbA1c']}%")
        
        print(f"\nRisk Assessment:")
        print(f"  Risk Level: {result['risk_level']}")
        print(f"  Confidence: {result['confidence']:.1f}%")
        
        print(f"\nProbability Breakdown:")
        for class_name, probability in result['probabilities'].items():
            if class_name == 'N':
                print(f"  No Diabetes: {probability:.1f}%")
            elif class_name == 'Y':
                print(f"  Diabetes: {probability:.1f}%")
            elif class_name == 'P':
                print(f"  Pre-diabetes: {probability:.1f}%")
        
        # Risk interpretation
        print(f"\nInterpretation:")
        if result['risk_level'] == 'High':
            print("  ⚠️  HIGH RISK: Patient shows strong indicators of diabetes")
            print("  Recommendation: Immediate medical consultation advised")
        elif result['risk_level'] == 'Low':
            print("  ✅ LOW RISK: Patient shows low indicators of diabetes")
            print("  Recommendation: Continue regular health monitoring")
        
        # Key risk factors
        print(f"\nKey Risk Factors Identified:")
        if patient_data['HbA1c'] > 6.5:
            print(f"  • High HbA1c level ({patient_data['HbA1c']}%)")
        if patient_data['BMI'] > 25:
            print(f"  • Elevated BMI ({patient_data['BMI']})")
        if patient_data['AGE'] > 45:
            print(f"  • Age over 45 ({patient_data['AGE']} years)")
    
    def run_interactive_assessment(self):
        """Run interactive diabetes risk assessment"""
        print("🏥 Diabetes Risk Prediction System")
        print("This system uses machine learning to assess diabetes risk")
        print("based on medical indicators and patient demographics.\n")
        
        # Train model if not already trained
        if not self.is_trained:
            self.train_model()
        
        while True:
            # Get patient data
            patient_data = self.get_patient_input()
            
            # Assess risk
            result = self.assess_risk(patient_data)
            
            # Display results
            self.display_results(result, patient_data)
            
            # Ask if user wants to continue
            print("\n" + "="*60)
            continue_assessment = input("Would you like to assess another patient? (Y/N): ").strip().upper()
            if continue_assessment != 'Y':
                break
        
        print("\nThank you for using the Diabetes Risk Prediction System!")

def main():
    predictor = DiabetesPredictorInterface()
    predictor.run_interactive_assessment()

if __name__ == "__main__":
    main()
