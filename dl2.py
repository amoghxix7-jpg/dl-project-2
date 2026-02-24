import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score

class ClinicalAI_Evaluator:
    """
    A professional-grade class to simulate the evaluation of a clinical AI model
    based on the methodologies proposed in the case study.
    
    This class integrates the work of all team members:
    - Charan: Model Training
    - Amogh: Explainability (Transparency)
    - Rohan: Certainty Quantification (Confidence Score)
    - Hari: User-Facing Dashboard
    - Rishik: Project Integration and Final Reporting
    """
    
    def __init__(self, model_name="Clinical_CNN_v1"):
        self.model_name = model_name
        self.predictions = None
        self.confidence_scores = None
        print(f"Project '{self.model_name}' initialized. Representative: Rishik[cite: 80].")

    # Role: Charan - Data Management and Model Training [cite: 70-71]
    def train_and_predict(self, test_data):
        """Simulates training a model and generating predictions."""
        print("\nStep 1: Training model on dataset (Charan's role)...")
        # In a real scenario, this would be a complex training process.
        # Here, we simulate predictions. Let's assume a slightly flawed model.
        # It makes one false positive and one false negative.
        # True labels: [1, 0, 1, 0, 1, 0, 0, 1] (1=Disease, 0=Healthy)
        self.predictions = np.array([1, 1, 0, 0, 1, 0, 0, 1]) # 1 FP, 1 FN
        print("Model training complete. Predictions generated.")
        return self.predictions

    # Role: Rohan - Quantifying AI's Certainty [cite: 75-76]
    def get_confidence_scores(self):
        """Simulates generating a confidence score for each prediction."""
        print("\nStep 2: Generating confidence scores (Rohan's role)...")
        # Generates a plausible confidence score for each prediction
        scores = []
        for pred in self.predictions:
             # Higher confidence for correct-looking predictions, lower for errors
            if pred == 1:
                scores.append(np.random.uniform(0.85, 0.98))
            else:
                scores.append(np.random.uniform(0.75, 0.90))
        self.confidence_scores = np.round(scores, 2)
        print("Confidence scores generated.")
        return self.confidence_scores

    # Role: Amogh - Making AI Reasoning Transparent [cite: 73-74]
    def get_explainability_info(self, case_index):
        """Simulates providing explainability for a specific case."""
        print(f"\nRequesting explainability for case #{case_index} (Amogh's role)...")
        return f"[INFO] Heatmap ready. Found 3 similar-looking scans in the dataset."

    # Core Evaluation Logic (Rishik's Integration)
    def run_full_evaluation(self, y_true, expert_opinions):
        """
        Runs the full suite of evaluations, including standard metrics,
        the cost-sensitive metric, and the expert concordance index.
        """
        print("\nStep 3: Running full evaluation suite (Rishik's role)...")
        
        # 1. Standard Metrics
        accuracy = accuracy_score(y_true, self.predictions)
        
        # 2. Chosen Solution: Cost-Sensitive Performance Metric [cite: 40]
        cost_fn = 100  # Penalty for a false negative [cite: 28]
        cost_fp = 40   # Penalty for a false positive [cite: 28]
        tn, fp, fn, tp = confusion_matrix(y_true, self.predictions).ravel()
        clinical_cost = (fp * cost_fp) + (fn * cost_fn)
        
        # 3. Prototype Idea: Expert Concordance Index (ECI) [cite: 56-59]
        agreements = np.sum(self.predictions == expert_opinions)
        total_cases = len(y_true)
        eci = (agreements / total_cases) * 100
        
        # Compile results
        self.results = {
            "Accuracy": f"{accuracy:.2%}",
            "Clinical Cost": clinical_cost,
            "Expert Concordance Index (ECI)": f"{eci:.2f}%",
            "False Positives (FP)": fp,
            "False Negatives (FN)": fn,
            "y_true": y_true,
            "expert_opinions": expert_opinions
        }
        print("Evaluation complete.")
        return self.results

    # Role: Hari - Building the User-Facing Application [cite: 77-79]
    def display_dashboard(self):
        """Displays the final results in a clear, user-friendly dashboard format."""
        print("\n" + "="*50)
        print(f"### AI DIAGNOSTIC MODEL REPORT: {self.model_name} ###")
        print("="*50)
        
        print("\n--- PERFORMANCE OVERVIEW ---")
        print(f"Standard Accuracy: {self.results['Accuracy']}")
        print(f"🎯 Expert Concordance Index (ECI): {self.results['Expert Concordance Index (ECI)']}")
        print(f"🚨 Clinical Cost Score: {self.results['Clinical Cost']} (Lower is better)")
        print(f"\nThis model is less reliable than experts and incurs a significant clinical cost due to a critical error.")

        print("\n--- ERROR ANALYSIS [cite: 14] ---")
        print(f"False Positives (patient distress, resource use): {self.results['False Positives (FP)']} case(s)")
        print(f"False Negatives (missed disease, high risk): {self.results['False Negatives (FN)']} case(s)")
        
        print("\n--- DETAILED CASE-BY-CASE ANALYSIS ---")
        print("Case | True Label | AI Prediction | Confidence | Expert Opinion | Agreement | Notes")
        print("-"*80)
        for i in range(len(self.results['y_true'])):
            true_label = self.results['y_true'][i]
            pred_label = self.predictions[i]
            expert_label = self.results['expert_opinions'][i]
            confidence = self.confidence_scores[i]
            agreement = "✅" if pred_label == expert_label else "❌"
            
            note = ""
            if true_label == 0 and pred_label == 1: note = "<- FALSE POSITIVE"
            if true_label == 1 and pred_label == 0: note = "<- FALSE NEGATIVE (CRITICAL)"
            
            print(f"{i:<4} | {true_label:<10} | {pred_label:<13} | {confidence:<10} | {expert_label:<14} | {agreement:<9} | {note}")
        
        print("="*50)

# --- Main Execution ---

# 1. Initialize the Project
evaluator = ClinicalAI_Evaluator()

# 2. Define Ground Truth and Expert Data
# Let's assume experts are 100% correct for this simulation.
# In reality, you'd collect opinions from multiple doctors[cite: 53].
y_true =          np.array([1, 0, 1, 0, 1, 0, 0, 1]) # Ground Truth
expert_opinions = np.array([1, 0, 1, 0, 1, 0, 0, 1]) # Experts' majority opinion

# 3. Run the Full Workflow
# Charan's Role
predictions = evaluator.train_and_predict(test_data=None) # test_data would be real images
# Rohan's Role
evaluator.get_confidence_scores()
# Rishik's Role
results = evaluator.run_full_evaluation(y_true, expert_opinions)
# Hari's Role
evaluator.display_dashboard()

# 4. Get Explainability for a Problematic Case (Amogh's Role)
# Let's check case #2, where the AI made a False Negative error.
explainability_report = evaluator.get_explainability_info(case_index=2)
print(explainability_report)