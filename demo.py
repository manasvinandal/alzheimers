"""
Demo script for Alzheimer's Disease Classification using ANFIS
This script demonstrates the complete pipeline with sample data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from data_preprocessor import AlzheimerDataPreprocessor
from anfis_model import ANFISClassifier, BaselineClassifier

def create_sample_data():
    """Create sample clinical data for demonstration"""
    print("Creating sample clinical data...")
    
    # Generate synthetic data with clinical features
    n_samples = 1000
    
    # Create realistic clinical data
    np.random.seed(42)
    
    # MMSE scores (0-30, higher is better)
    mmse_normal = np.random.normal(28, 2, 400)
    mmse_mci = np.random.normal(24, 3, 300)
    mmse_ad = np.random.normal(18, 4, 300)
    mmse = np.concatenate([mmse_normal, mmse_mci, mmse_ad])
    mmse = np.clip(mmse, 0, 30)
    
    # CDR scores (0-3, higher is worse)
    cdr_normal = np.random.choice([0, 0.5], size=400, p=[0.8, 0.2])
    cdr_mci = np.random.choice([0.5, 1], size=300, p=[0.7, 0.3])
    cdr_ad = np.random.choice([1, 2, 3], size=300, p=[0.4, 0.4, 0.2])
    cdr = np.concatenate([cdr_normal, cdr_mci, cdr_ad])
    
    # Age (50-90)
    age_normal = np.random.normal(65, 8, 400)
    age_mci = np.random.normal(72, 7, 300)
    age_ad = np.random.normal(78, 6, 300)
    age = np.concatenate([age_normal, age_mci, age_ad])
    age = np.clip(age, 50, 90)
    
    # Education (years, 0-20)
    education = np.random.normal(12, 4, n_samples)
    education = np.clip(education, 0, 20)
    
    # SES (socioeconomic status, 1-5)
    ses = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1])
    
    # Gender (0=Male, 1=Female)
    gender = np.random.choice([0, 1], size=n_samples)
    
    # eTIV (estimated total intracranial volume)
    etiv = np.random.normal(1500, 150, n_samples)
    
    # nWBV (normalized whole brain volume)
    nwbv_normal = np.random.normal(0.75, 0.05, 400)
    nwbv_mci = np.random.normal(0.70, 0.06, 300)
    nwbv_ad = np.random.normal(0.65, 0.07, 300)
    nwbv = np.concatenate([nwbv_normal, nwbv_mci, nwbv_ad])
    nwbv = np.clip(nwbv, 0.4, 0.9)
    
    # Create diagnosis labels
    diagnosis = ['Normal'] * 400 + ['MCI'] * 300 + ['AD'] * 300
    
    # Create DataFrame
    data = pd.DataFrame({
        'mmse': mmse,
        'cdr': cdr,
        'age': age,
        'education': education,
        'ses': ses,
        'gender': gender,
        'etiv': etiv,
        'nwbv': nwbv,
        'diagnosis': diagnosis
    })
    
    # Shuffle the data
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Sample data created with {len(data)} samples")
    print(f"Diagnosis distribution:\n{data['diagnosis'].value_counts()}")
    
    return data

def run_demo():
    """Run the complete demo pipeline"""
    print("="*80)
    print("ALZHEIMER'S DISEASE CLASSIFICATION DEMO")
    print("Using ANFIS (Adaptive Neuro-Fuzzy Inference System)")
    print("="*80)
    
    # Step 1: Create sample data
    print("\n1. Creating sample clinical data...")
    data = create_sample_data()
    
    # Step 2: Preprocess data
    print("\n2. Preprocessing data...")
    preprocessor = AlzheimerDataPreprocessor()
    
    X, y, df_processed = preprocessor.preprocess_pipeline(
        data,
        target_column='diagnosis',
        imputation_strategy='auto',
        normalization_method='standard',
        balance_method='smote',
        feature_selection_method='mutual_info',
        n_features=6
    )
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        X, y, test_size=0.3, random_state=42, stratify=True
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Features: {list(X.columns)}")
    
    # Step 3: Train ANFIS model
    print("\n3. Training ANFIS model...")
    anfis_model = ANFISClassifier(
        n_rules=12,
        n_epochs=50,
        learning_rate=0.01,
        verbose=True
    )
    
    anfis_model.fit(X_train, y_train)
    
    # Step 4: Train baseline models
    print("\n4. Training baseline models...")
    baseline_models = BaselineClassifier()
    baseline_results = baseline_models.train_and_evaluate(X_train, X_test, y_train, y_test)
    
    # Step 5: Evaluate ANFIS
    print("\n5. Evaluating ANFIS model...")
    anfis_accuracy = anfis_model.evaluate_model(X_test, y_test, list(X.columns))
    
    # Step 6: Compare models
    print("\n6. Model comparison...")
    all_results = {'ANFIS': anfis_accuracy}
    all_results.update(baseline_results)
    
    print("\n" + "="*50)
    print("MODEL PERFORMANCE COMPARISON")
    print("="*50)
    for model, accuracy in all_results.items():
        print(f"{model:20s}: {accuracy:.4f}")
    
    # Create comparison plot
    plt.figure(figsize=(12, 6))
    models = list(all_results.keys())
    accuracies = list(all_results.values())
    
    bars = plt.bar(models, accuracies, color=['red' if m == 'ANFIS' else 'blue' for m in models])
    plt.title('Model Performance Comparison', fontsize=14, fontweight='bold')
    plt.xlabel('Models', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Step 7: Extract and interpret rules
    print("\n7. Extracting fuzzy rules...")
    rules = anfis_model.get_rules()
    
    print(f"\nTotal rules generated: {len(rules)}")
    print("\nSample fuzzy rules:")
    print("-" * 80)
    for i, rule in enumerate(rules[:8], 1):  # Show first 8 rules
        print(f"{i:2d}. {rule}")
    
    # Step 8: Feature importance
    print("\n8. Feature importance analysis...")
    feature_importance = {}
    for rule in anfis_model.rules:
        for feature_idx, _ in rule.antecedents:
            feature_name = list(X.columns)[feature_idx] if feature_idx < len(X.columns) else f"Feature_{feature_idx}"
            feature_importance[feature_name] = feature_importance.get(feature_name, 0) + rule.weight
    
    print("\nFeature importance (based on rule weights):")
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    for feature, importance in sorted_features:
        print(f"  {feature:15s}: {importance:.3f}")
    
    # Step 9: Clinical interpretation
    print("\n9. Clinical interpretation...")
    print("\nKey findings:")
    print("- ANFIS model provides interpretable rules for clinical decision making")
    print("- Model can identify patterns in clinical features that predict disease progression")
    print("- Fuzzy rules can be translated to clinical guidelines")
    print("- Model performance is competitive with traditional machine learning methods")
    
    print("\n" + "="*80)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    return anfis_model, all_results, rules

def main():
    """Main function to run the demo"""
    try:
        anfis_model, results, rules = run_demo()
        
        print("\nTo run with real Kaggle data:")
        print("1. Set up your Kaggle API key")
        print("2. Run: python main_pipeline.py")
        
    except Exception as e:
        print(f"Error in demo: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
