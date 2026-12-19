"""
High Accuracy ANFIS Pipeline for Alzheimer's Disease Classification
Target: 0.8890 accuracy using advanced techniques
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

# Import our advanced modules
from advanced_preprocessor import AdvancedAlzheimerDataPreprocessor
from advanced_anfis import AdvancedANFISClassifier, HyperparameterOptimizer

class HighAccuracyPipeline:
    """Pipeline optimized for maximum accuracy (target: 0.8890)"""
    
    def __init__(self, data_dir='data', results_dir='results'):
        self.data_dir = data_dir
        self.results_dir = results_dir
        
        # Create directories
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        
        # Initialize components
        self.preprocessor = AdvancedAlzheimerDataPreprocessor()
        self.anfis_model = None
        self.optimized_params = None
        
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
    
    def preprocess_data_advanced(self):
        """Advanced preprocessing for maximum accuracy"""
        print("\n" + "="*80)
        print("STEP 2: ADVANCED DATA PREPROCESSING")
        print("="*80)
        
        if self.combined_data is None:
            print("No data to preprocess! Run load_sample_data() first.")
            return None
        
        # Preprocess the data with advanced pipeline
        X, y, df_processed = self.preprocessor.preprocess_pipeline(
            self.combined_data,
            target_column='diagnosis',
            imputation_strategy='iterative_enhanced',
            normalization_method='quantile',
            balance_method='svm_smote',
            feature_selection_method='ensemble_advanced',
            n_features=25,
            apply_feature_engineering=True
        )
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Split data with validation set
        X_temp, X_test, y_temp, y_test = self.preprocessor.split_data(
            X, y, test_size=0.2, random_state=42, stratify=True
        )
        
        X_train, X_val, y_train, y_val = self.preprocessor.split_data(
            X_temp, y_temp, test_size=0.25, random_state=42, stratify=True
        )
        
        # Store data
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        
        print(f"\nAdvanced preprocessing completed!")
        print(f"Training set: {self.X_train.shape}")
        print(f"Validation set: {self.X_val.shape}")
        print(f"Test set: {self.X_test.shape}")
        print(f"Selected features: {self.feature_names}")
        
        return X, y
    
    def optimize_hyperparameters(self):
        """Optimize hyperparameters for maximum accuracy"""
        print("\n" + "="*80)
        print("STEP 3: HYPERPARAMETER OPTIMIZATION")
        print("="*80)
        
        if self.X_train is None:
            print("No training data available! Run preprocess_data_advanced() first.")
            return None
        
        # Create optimizer
        optimizer = HyperparameterOptimizer(
            self.X_train, self.y_train, 
            self.X_val, self.y_val
        )
        
        # Optimize hyperparameters
        best_params, best_score = optimizer.optimize()
        
        self.optimized_params = best_params
        print(f"Best parameters found: {best_params}")
        print(f"Best validation score: {best_score:.4f}")
        
        return best_params
    
    def train_advanced_anfis(self):
        """Train the advanced ANFIS model with optimized parameters"""
        print("\n" + "="*80)
        print("STEP 4: TRAINING ADVANCED ANFIS MODEL")
        print("="*80)
        
        if self.X_train is None:
            print("No training data available! Run preprocess_data_advanced() first.")
            return None
        
        # Use optimized parameters if available
        if self.optimized_params:
            params = self.optimized_params
            print(f"Using optimized parameters: {params}")
        else:
            # Use default high-performance parameters
            params = {
                'n_rules': 60,
                'learning_rate': 0.005,
                'regularization': 0.001,
                'membership_type': 'gaussian',
                'rule_generation': 'genetic'
            }
            print(f"Using default high-performance parameters: {params}")
        
        # Initialize and train advanced ANFIS
        self.anfis_model = AdvancedANFISClassifier(
            n_rules=params['n_rules'],
            n_epochs=500,
            learning_rate=params['learning_rate'],
            regularization=params['regularization'],
            membership_type=params['membership_type'],
            rule_generation=params['rule_generation'],
            adaptive_learning=True,
            rule_pruning=True,
            verbose=True
        )
        
        print("Training advanced ANFIS model...")
        self.anfis_model.fit(self.X_train, self.y_train)
        
        print("Advanced ANFIS training completed!")
        
        # Plot training history
        self.anfis_model.plot_training_history()
        
        return self.anfis_model
    
    def train_baseline_models(self):
        """Train baseline models for comparison"""
        print("\n" + "="*80)
        print("STEP 5: TRAINING BASELINE MODELS")
        print("="*80)
        
        if self.X_train is None:
            print("No training data available! Run preprocess_data_advanced() first.")
            return None
        
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
        from sklearn.svm import SVC
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.neural_network import MLPClassifier
        
        baseline_models = {
            'Random Forest': RandomForestClassifier(n_estimators=500, max_depth=20, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=500, learning_rate=0.1, max_depth=10, random_state=42),
            'Extra Trees': ExtraTreesClassifier(n_estimators=500, max_depth=20, random_state=42),
            'SVM': SVC(random_state=42, probability=True, C=10, gamma='scale'),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=2000, C=10),
            'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=20),
            'Neural Network': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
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
        print("STEP 6: MODEL EVALUATION AND COMPARISON")
        print("="*80)
        
        if self.anfis_model is None:
            print("ANFIS model not trained! Run train_advanced_anfis() first.")
            return None
        
        # Evaluate ANFIS
        print("Evaluating advanced ANFIS model...")
        anfis_accuracy, anfis_f1_macro, anfis_f1_weighted = self.anfis_model.evaluate_model(
            self.X_test, self.y_test, self.feature_names
        )
        
        # Train and evaluate baselines
        baseline_results = self.train_baseline_models()
        
        # Compare results
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        all_results = {
            'Advanced ANFIS': {'accuracy': anfis_accuracy, 'f1_macro': anfis_f1_macro, 'f1_weighted': anfis_f1_weighted}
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
        
        # Check if target accuracy achieved
        if anfis_accuracy >= 0.8890:
            print(f"\n🎉 TARGET ACCURACY ACHIEVED! {anfis_accuracy:.4f} >= 0.8890")
        else:
            print(f"\n📈 Current accuracy: {anfis_accuracy:.4f}, Target: 0.8890")
            print("Consider further optimization or ensemble methods")
        
        return all_results
    
    def cross_validate_model(self):
        """Perform cross-validation for robust evaluation"""
        print("\n" + "="*80)
        print("STEP 7: CROSS-VALIDATION ANALYSIS")
        print("="*80)
        
        if self.anfis_model is None:
            print("ANFIS model not trained!")
            return None
        
        # Combine training and validation data for CV
        X_cv = pd.concat([self.X_train, self.X_val], ignore_index=True)
        y_cv = pd.concat([self.y_train, self.y_val], ignore_index=True)
        
        # Perform 5-fold cross-validation
        cv_scores = cross_val_score(
            self.anfis_model, X_cv, y_cv, 
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring='accuracy'
        )
        
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return cv_scores
    
    def extract_and_interpret_rules(self):
        """Extract and interpret fuzzy rules"""
        print("\n" + "="*80)
        print("STEP 8: RULE EXTRACTION AND INTERPRETATION")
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
    
    def generate_comprehensive_report(self):
        """Generate comprehensive analysis report"""
        print("\n" + "="*80)
        print("GENERATING COMPREHENSIVE REPORT")
        print("="*80)
        
        report = []
        report.append("# High Accuracy Alzheimer's Disease Classification Report")
        report.append("## Using Advanced ANFIS (Target: 0.8890 accuracy)")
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
            report.append(f"- Advanced ANFIS Accuracy: {anfis_accuracy:.4f}")
            report.append(f"- Advanced ANFIS F1-Score (Macro): {anfis_f1_macro:.4f}")
            report.append(f"- Advanced ANFIS F1-Score (Weighted): {anfis_f1_weighted:.4f}")
            report.append(f"- Target Accuracy: 0.8890")
            if anfis_accuracy >= 0.8890:
                report.append(f"- ✅ TARGET ACHIEVED!")
            else:
                report.append(f"- ❌ Target not reached (gap: {0.8890 - anfis_accuracy:.4f})")
            report.append("")
        
        # Rules
        if self.anfis_model is not None:
            rules = self.anfis_model.get_rules()
            report.append("## Fuzzy Rules")
            for i, rule in enumerate(rules[:20], 1):  # Show first 20 rules
                report.append(f"{i}. {rule}")
            report.append("")
        
        # Save report
        report_text = "\n".join(report)
        with open(os.path.join(self.results_dir, 'high_accuracy_analysis_report.md'), 'w') as f:
            f.write(report_text)
        
        print("Report saved to results/high_accuracy_analysis_report.md")
        return report_text
    
    def run_complete_pipeline(self):
        """Run the complete high-accuracy pipeline"""
        print("Starting High Accuracy Alzheimer's Disease Classification Pipeline")
        print("Target: 0.8890 accuracy using advanced techniques")
        print("="*80)
        
        try:
            # Step 1: Load sample data
            self.load_sample_data()
            
            # Step 2: Advanced preprocessing
            self.preprocess_data_advanced()
            
            # Step 3: Hyperparameter optimization
            self.optimize_hyperparameters()
            
            # Step 4: Train advanced ANFIS
            self.train_advanced_anfis()
            
            # Step 5: Train baseline models
            self.train_baseline_models()
            
            # Step 6: Evaluate models
            self.evaluate_models()
            
            # Step 7: Cross-validation
            self.cross_validate_model()
            
            # Step 8: Extract and interpret rules
            self.extract_and_interpret_rules()
            
            # Step 9: Generate report
            self.generate_comprehensive_report()
            
            print("\n" + "="*80)
            print("HIGH ACCURACY PIPELINE COMPLETED!")
            print("="*80)
            
        except Exception as e:
            print(f"Error in pipeline: {str(e)}")
            import traceback
            traceback.print_exc()

def main():
    """Main function to run the high-accuracy pipeline"""
    # Create and run pipeline
    pipeline = HighAccuracyPipeline()
    pipeline.run_complete_pipeline()

if __name__ == "__main__":
    main()
