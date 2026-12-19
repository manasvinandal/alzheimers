"""
Run the improved ANFIS pipeline with sample datasets
This version works without Kaggle API by using the created sample datasets
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# Import our improved modules
from improved_preprocessor import ImprovedAlzheimerDataPreprocessor
from improved_anfis import ImprovedANFISClassifier, EnsembleANFIS

class SampleDataPipeline:
    """Pipeline for running ANFIS with sample datasets"""
    
    def __init__(self, data_dir='data', results_dir='results'):
        self.data_dir = data_dir
        self.results_dir = results_dir
        
        # Create directories
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        
        # Initialize components
        self.preprocessor = ImprovedAlzheimerDataPreprocessor()
        self.anfis_model = None
        self.ensemble_model = None
        
        # Store processed data
        self.combined_data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        
    def load_sample_data(self):
        """Load the sample datasets"""
        print("="*80)
        print("LOADING SAMPLE ALZHEIMER'S DISEASE DATASETS")
        print("="*80)
        
        # Check if combined dataset exists
        combined_path = os.path.join(self.data_dir, 'combined_alzheimer_datasets.csv')
        
        if os.path.exists(combined_path):
            print(f"Loading combined dataset from: {combined_path}")
            self.combined_data = pd.read_csv(combined_path)
            print(f"✓ Loaded {len(self.combined_data)} samples")
            print(f"Columns: {list(self.combined_data.columns)}")
            print(f"Dataset sources: {self.combined_data['dataset_source'].value_counts().to_dict()}")
            print(f"Diagnosis distribution:\n{self.combined_data['diagnosis'].value_counts()}")
            return self.combined_data
        else:
            print("✗ Combined dataset not found!")
            print("Please run: python3 create_sample_datasets.py")
            return None
    
    def preprocess_data(self):
        """Preprocess the combined dataset"""
        print("\n" + "="*80)
        print("STEP 2: DATA PREPROCESSING")
        print("="*80)
        
        if self.combined_data is None:
            print("No data to preprocess! Run load_sample_data() first.")
            return None
        
        # Preprocess the data with improved pipeline
        X, y, df_processed = self.preprocessor.preprocess_pipeline(
            self.combined_data,
            target_column='diagnosis',
            imputation_strategy='iterative',
            normalization_method='robust',
            balance_method='borderline_smote',
            feature_selection_method='ensemble',
            n_features=12,
            apply_feature_engineering=True
        )
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = self.preprocessor.split_data(
            X, y, test_size=0.3, random_state=42, stratify=True
        )
        
        print(f"\nPreprocessing completed!")
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        print(f"Selected features: {self.feature_names}")
        
        # Plot feature distributions
        self.preprocessor.plot_feature_distributions(self.X_train, self.y_train)
        
        # Plot correlation matrix
        self.preprocessor.plot_correlation_matrix(self.X_train)
        
        return X, y
    
    def train_anfis_model(self):
        """Train the improved ANFIS model"""
        print("\n" + "="*80)
        print("STEP 3: TRAINING IMPROVED ANFIS MODEL")
        print("="*80)
        
        if self.X_train is None:
            print("No training data available! Run preprocess_data() first.")
            return None
        
        # Initialize and train improved ANFIS
        self.anfis_model = ImprovedANFISClassifier(
            n_rules=30,
            n_epochs=200,
            learning_rate=0.01,
            membership_type='gaussian',
            adaptive_learning=True,
            rule_pruning=True,
            verbose=True
        )
        
        print("Training improved ANFIS model...")
        self.anfis_model.fit(self.X_train, self.y_train)
        
        print("ANFIS training completed!")
        
        # Plot membership functions
        self.anfis_model.plot_membership_functions(self.feature_names)
        
        # Plot training history
        self.anfis_model.plot_training_history()
        
        # Train ensemble model
        print("Training ensemble ANFIS...")
        self.ensemble_model = EnsembleANFIS(
            n_models=5,
            n_rules=25,
            n_epochs=150,
            learning_rate=0.01,
            membership_type='gaussian',
            adaptive_learning=True,
            rule_pruning=True
        )
        self.ensemble_model.fit(self.X_train, self.y_train)
        print("Ensemble ANFIS training completed!")
        
        return self.anfis_model
    
    def train_baseline_models(self):
        """Train baseline models for comparison"""
        print("\n" + "="*80)
        print("STEP 4: TRAINING BASELINE MODELS")
        print("="*80)
        
        if self.X_train is None:
            print("No training data available! Run preprocess_data() first.")
            return None
        
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.svm import SVC
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        
        baseline_models = {
            'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
            'SVM': SVC(random_state=42, probability=True),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42)
        }
        
        baseline_results = {}
        for name, model in baseline_models.items():
            print(f"Training {name}...")
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_test)
            accuracy = accuracy_score(self.y_test, y_pred)
            f1_macro = f1_score(self.y_test, y_pred, average='macro')
            f1_weighted = f1_score(self.y_test, y_pred, average='weighted')
            baseline_results[name] = {'accuracy': accuracy, 'f1_macro': f1_macro, 'f1_weighted': f1_weighted}
            print(f"{name} - Accuracy: {accuracy:.4f}, F1-Macro: {f1_macro:.4f}")
        
        return baseline_results
    
    def evaluate_models(self):
        """Evaluate all models and compare performance"""
        print("\n" + "="*80)
        print("STEP 5: MODEL EVALUATION AND COMPARISON")
        print("="*80)
        
        if self.anfis_model is None:
            print("ANFIS model not trained! Run train_anfis_model() first.")
            return None
        
        # Evaluate ANFIS
        print("Evaluating improved ANFIS model...")
        anfis_accuracy, anfis_f1_macro, anfis_f1_weighted = self.anfis_model.evaluate_model(
            self.X_test, self.y_test, self.feature_names
        )
        
        # Evaluate ensemble ANFIS
        print("Evaluating ensemble ANFIS...")
        ensemble_pred = self.ensemble_model.predict(self.X_test)
        ensemble_accuracy = accuracy_score(self.y_test, ensemble_pred)
        ensemble_f1_macro = f1_score(self.y_test, ensemble_pred, average='macro')
        ensemble_f1_weighted = f1_score(self.y_test, ensemble_pred, average='weighted')
        
        print(f"Ensemble ANFIS - Accuracy: {ensemble_accuracy:.4f}, F1-Macro: {ensemble_f1_macro:.4f}")
        
        # Train and evaluate baselines
        baseline_results = self.train_baseline_models()
        
        # Compare results
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        all_results = {
            'Improved ANFIS': {'accuracy': anfis_accuracy, 'f1_macro': anfis_f1_macro, 'f1_weighted': anfis_f1_weighted},
            'Ensemble ANFIS': {'accuracy': ensemble_accuracy, 'f1_macro': ensemble_f1_macro, 'f1_weighted': ensemble_f1_weighted}
        }
        all_results.update(baseline_results)
        
        # Create comparison plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        models = list(all_results.keys())
        accuracies = [all_results[model]['accuracy'] for model in models]
        f1_scores = [all_results[model]['f1_macro'] for model in models]
        colors = ['red' if 'ANFIS' in model else 'blue' for model in models]
        
        # Accuracy comparison
        bars1 = ax1.bar(models, accuracies, color=colors)
        ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0, 1)
        ax1.tick_params(axis='x', rotation=45)
        
        for bar, acc in zip(bars1, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # F1-Score comparison
        bars2 = ax2.bar(models, f1_scores, color=colors)
        ax2.set_title('Model F1-Score (Macro) Comparison', fontsize=14, fontweight='bold')
        ax2.set_ylabel('F1-Score (Macro)')
        ax2.set_ylim(0, 1)
        ax2.tick_params(axis='x', rotation=45)
        
        for bar, f1 in zip(bars2, f1_scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{f1:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed comparison
        print("\nDetailed Results:")
        print(f"{'Model':<20} {'Accuracy':<10} {'F1-Macro':<10} {'F1-Weighted':<12}")
        print("-" * 60)
        for model, results in all_results.items():
            if isinstance(results, dict):
                print(f"{model:<20} {results['accuracy']:<10.4f} {results['f1_macro']:<10.4f} {results['f1_weighted']:<12.4f}")
            else:
                print(f"{model:<20} {results:<10.4f}")
        
        return all_results
    
    def extract_and_interpret_rules(self):
        """Extract and interpret fuzzy rules"""
        print("\n" + "="*80)
        print("STEP 6: RULE EXTRACTION AND INTERPRETATION")
        print("="*80)
        
        if self.anfis_model is None:
            print("ANFIS model not trained!")
            return None
        
        # Get all rules
        rules = self.anfis_model.get_rules()
        
        print(f"Total number of rules: {len(rules)}")
        print("\nFuzzy Rules (showing all):")
        print("-" * 100)
        
        for i, rule in enumerate(rules, 1):
            print(f"{i:2d}. {rule}")
        
        # Analyze rule patterns
        print("\n" + "="*60)
        print("RULE ANALYSIS")
        print("="*60)
        
        # Count rules per class
        class_rule_counts = {}
        for rule in self.anfis_model.rules:
            class_label = rule.consequent
            class_rule_counts[class_label] = class_rule_counts.get(class_label, 0) + 1
        
        print("Rules per class:")
        for class_label, count in class_rule_counts.items():
            print(f"  {class_label}: {count} rules")
        
        # Find most important features
        feature_importance = {}
        for rule in self.anfis_model.rules:
            for feature_idx, _ in rule.antecedents:
                feature_name = self.feature_names[feature_idx] if feature_idx < len(self.feature_names) else f"Feature_{feature_idx}"
                feature_importance[feature_name] = feature_importance.get(feature_name, 0) + rule.weight
        
        print("\nFeature importance (based on rule weights):")
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        for feature, importance in sorted_features:
            print(f"  {feature}: {importance:.3f}")
        
        return rules
    
    def generate_report(self):
        """Generate comprehensive analysis report"""
        print("\n" + "="*80)
        print("GENERATING COMPREHENSIVE REPORT")
        print("="*80)
        
        report = []
        report.append("# Alzheimer's Disease Classification Report")
        report.append("## Using Improved ANFIS (Adaptive Neuro-Fuzzy Inference System)")
        report.append("## Sample Dataset Analysis")
        report.append("")
        
        # Dataset information
        if self.combined_data is not None:
            report.append("## Dataset Information")
            report.append(f"- Total samples: {len(self.combined_data)}")
            report.append(f"- Features: {list(self.combined_data.columns)}")
            report.append(f"- Classes: {self.combined_data['diagnosis'].value_counts().to_dict()}")
            report.append(f"- Dataset sources: {self.combined_data['dataset_source'].value_counts().to_dict()}")
            report.append("")
        
        # Model performance
        if self.anfis_model is not None:
            anfis_accuracy, anfis_f1_macro, anfis_f1_weighted = self.anfis_model.evaluate_model(
                self.X_test, self.y_test, self.feature_names
            )
            report.append("## Model Performance")
            report.append(f"- Improved ANFIS Accuracy: {anfis_accuracy:.4f}")
            report.append(f"- Improved ANFIS F1-Score (Macro): {anfis_f1_macro:.4f}")
            report.append(f"- Improved ANFIS F1-Score (Weighted): {anfis_f1_weighted:.4f}")
            report.append("")
        
        # Rules
        if self.anfis_model is not None:
            rules = self.anfis_model.get_rules()
            report.append("## Fuzzy Rules")
            for i, rule in enumerate(rules[:15], 1):  # Show first 15 rules
                report.append(f"{i}. {rule}")
            report.append("")
        
        # Save report
        report_text = "\n".join(report)
        with open(os.path.join(self.results_dir, 'sample_data_analysis_report.md'), 'w') as f:
            f.write(report_text)
        
        print("Report saved to results/sample_data_analysis_report.md")
        return report_text
    
    def run_complete_pipeline(self):
        """Run the complete pipeline with sample data"""
        print("Starting Complete Alzheimer's Disease Classification Pipeline")
        print("Using Sample Datasets (No Kaggle API Required)")
        print("="*80)
        
        try:
            # Step 1: Load sample data
            self.load_sample_data()
            
            # Step 2: Preprocess data
            self.preprocess_data()
            
            # Step 3: Train ANFIS model
            self.train_anfis_model()
            
            # Step 4: Train baseline models
            self.train_baseline_models()
            
            # Step 5: Evaluate models
            self.evaluate_models()
            
            # Step 6: Extract and interpret rules
            self.extract_and_interpret_rules()
            
            # Step 7: Generate report
            self.generate_report()
            
            print("\n" + "="*80)
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*80)
            
        except Exception as e:
            print(f"Error in pipeline: {str(e)}")
            import traceback
            traceback.print_exc()

def main():
    """Main function to run the pipeline with sample data"""
    # Create and run pipeline
    pipeline = SampleDataPipeline()
    pipeline.run_complete_pipeline()

if __name__ == "__main__":
    main()
