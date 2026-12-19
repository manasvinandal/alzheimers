"""
Improved Demo script for Alzheimer's Disease Classification using Enhanced ANFIS
Demonstrates improved accuracy and F1 score with advanced techniques
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Import our improved modules
from improved_preprocessor import ImprovedAlzheimerDataPreprocessor
from improved_anfis import ImprovedANFISClassifier, EnsembleANFIS

def create_enhanced_sample_data():
    """Create enhanced sample clinical data with more realistic patterns"""
    print("Creating enhanced sample clinical data...")
    
    # Generate synthetic data with clinical features
    n_samples = 1500  # Increased sample size
    
    # Create realistic clinical data with more complex patterns
    np.random.seed(42)
    
    # MMSE scores (0-30, higher is better) - more realistic distribution
    mmse_normal = np.random.normal(28.5, 1.5, 500)
    mmse_mci = np.random.normal(24.5, 2.5, 500)
    mmse_ad = np.random.normal(18.5, 3.5, 500)
    mmse = np.concatenate([mmse_normal, mmse_mci, mmse_ad])
    mmse = np.clip(mmse, 0, 30)
    
    # CDR scores (0-3, higher is worse) - more realistic progression
    cdr_normal = np.random.choice([0, 0.5], size=500, p=[0.9, 0.1])
    cdr_mci = np.random.choice([0.5, 1], size=500, p=[0.6, 0.4])
    cdr_ad = np.random.choice([1, 2, 3], size=500, p=[0.3, 0.5, 0.2])
    cdr = np.concatenate([cdr_normal, cdr_mci, cdr_ad])
    
    # Age (50-90) - more realistic age distribution
    age_normal = np.random.normal(68, 6, 500)
    age_mci = np.random.normal(74, 5, 500)
    age_ad = np.random.normal(79, 4, 500)
    age = np.concatenate([age_normal, age_mci, age_ad])
    age = np.clip(age, 50, 90)
    
    # Education (years, 0-20) - correlated with MMSE
    education_normal = np.random.normal(14, 3, 500)
    education_mci = np.random.normal(12, 3.5, 500)
    education_ad = np.random.normal(10, 4, 500)
    education = np.concatenate([education_normal, education_mci, education_ad])
    education = np.clip(education, 0, 20)
    
    # SES (socioeconomic status, 1-5) - correlated with education
    ses_normal = np.random.choice([3, 4, 5], size=500, p=[0.2, 0.4, 0.4])
    ses_mci = np.random.choice([2, 3, 4], size=500, p=[0.3, 0.4, 0.3])
    ses_ad = np.random.choice([1, 2, 3], size=500, p=[0.4, 0.4, 0.2])
    ses = np.concatenate([ses_normal, ses_mci, ses_ad])
    
    # Gender (0=Male, 1=Female) - slight bias
    gender_normal = np.random.choice([0, 1], size=500, p=[0.45, 0.55])
    gender_mci = np.random.choice([0, 1], size=500, p=[0.5, 0.5])
    gender_ad = np.random.choice([0, 1], size=500, p=[0.55, 0.45])
    gender = np.concatenate([gender_normal, gender_mci, gender_ad])
    
    # eTIV (estimated total intracranial volume) - age-related
    etiv_normal = np.random.normal(1520, 120, 500)
    etiv_mci = np.random.normal(1480, 130, 500)
    etiv_ad = np.random.normal(1450, 140, 500)
    etiv = np.concatenate([etiv_normal, etiv_mci, etiv_ad])
    
    # nWBV (normalized whole brain volume) - disease-related
    nwbv_normal = np.random.normal(0.78, 0.04, 500)
    nwbv_mci = np.random.normal(0.72, 0.05, 500)
    nwbv_ad = np.random.normal(0.65, 0.06, 500)
    nwbv = np.concatenate([nwbv_normal, nwbv_mci, nwbv_ad])
    nwbv = np.clip(nwbv, 0.4, 0.9)
    
    # Add some noise and correlations
    # MMSE and age correlation
    mmse = mmse - (age - 70) * 0.1
    
    # Education and MMSE correlation
    mmse = mmse + (education - 12) * 0.2
    
    # Ensure MMSE stays in valid range
    mmse = np.clip(mmse, 0, 30)
    
    # Create diagnosis labels
    diagnosis = ['Normal'] * 500 + ['MCI'] * 500 + ['AD'] * 500
    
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
    
    print(f"Enhanced sample data created with {len(data)} samples")
    print(f"Diagnosis distribution:\n{data['diagnosis'].value_counts()}")
    
    return data

def run_improved_demo():
    """Run the improved demo pipeline"""
    print("="*80)
    print("IMPROVED ALZHEIMER'S DISEASE CLASSIFICATION DEMO")
    print("Using Enhanced ANFIS with Advanced Techniques")
    print("="*80)
    
    # Step 1: Create enhanced sample data
    print("\n1. Creating enhanced sample clinical data...")
    data = create_enhanced_sample_data()
    
    # Step 2: Preprocess data with improved pipeline
    print("\n2. Preprocessing data with improved pipeline...")
    preprocessor = ImprovedAlzheimerDataPreprocessor()
    
    X, y, df_processed = preprocessor.preprocess_pipeline(
        data,
        target_column='diagnosis',
        imputation_strategy='iterative',
        normalization_method='robust',
        balance_method='borderline_smote',
        feature_selection_method='ensemble',
        n_features=12,
        apply_feature_engineering=True
    )
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        X, y, test_size=0.3, random_state=42, stratify=True
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Features: {list(X.columns)}")
    
    # Plot feature importance
    preprocessor.plot_feature_importance(X_train, y_train, top_n=12)
    
    # Step 3: Train improved ANFIS model
    print("\n3. Training improved ANFIS model...")
    anfis_model = ImprovedANFISClassifier(
        n_rules=25,
        n_epochs=150,
        learning_rate=0.01,
        membership_type='gaussian',
        adaptive_learning=True,
        rule_pruning=True,
        verbose=True
    )
    
    anfis_model.fit(X_train, y_train)
    
    # Plot training history
    anfis_model.plot_training_history()
    
    # Step 4: Train ensemble ANFIS
    print("\n4. Training ensemble ANFIS...")
    ensemble_anfis = EnsembleANFIS(
        n_models=5,
        n_rules=20,
        n_epochs=100,
        learning_rate=0.01,
        membership_type='gaussian',
        adaptive_learning=True,
        rule_pruning=True
    )
    
    ensemble_anfis.fit(X_train, y_train)
    
    # Step 5: Train baseline models for comparison
    print("\n5. Training baseline models...")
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
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        baseline_results[name] = {'accuracy': accuracy, 'f1_macro': f1_macro, 'f1_weighted': f1_weighted}
        print(f"{name} - Accuracy: {accuracy:.4f}, F1-Macro: {f1_macro:.4f}")
    
    # Step 6: Evaluate improved ANFIS
    print("\n6. Evaluating improved ANFIS model...")
    anfis_accuracy, anfis_f1_macro, anfis_f1_weighted = anfis_model.evaluate_model(
        X_test, y_test, list(X.columns)
    )
    
    # Step 7: Evaluate ensemble ANFIS
    print("\n7. Evaluating ensemble ANFIS...")
    ensemble_pred = ensemble_anfis.predict(X_test)
    ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
    ensemble_f1_macro = f1_score(y_test, ensemble_pred, average='macro')
    ensemble_f1_weighted = f1_score(y_test, ensemble_pred, average='weighted')
    
    print(f"Ensemble ANFIS - Accuracy: {ensemble_accuracy:.4f}, F1-Macro: {ensemble_f1_macro:.4f}")
    
    # Step 8: Compare all models
    print("\n8. Model comparison...")
    all_results = {
        'Improved ANFIS': {'accuracy': anfis_accuracy, 'f1_macro': anfis_f1_macro, 'f1_weighted': anfis_f1_weighted},
        'Ensemble ANFIS': {'accuracy': ensemble_accuracy, 'f1_macro': ensemble_f1_macro, 'f1_weighted': ensemble_f1_weighted}
    }
    all_results.update(baseline_results)
    
    # Create comparison plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Accuracy comparison
    models = list(all_results.keys())
    accuracies = [all_results[model]['accuracy'] for model in models]
    colors = ['red' if 'ANFIS' in model else 'blue' for model in models]
    
    bars1 = ax1.bar(models, accuracies, color=colors)
    ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Accuracy')
    ax1.set_ylim(0, 1)
    ax1.tick_params(axis='x', rotation=45)
    
    for bar, acc in zip(bars1, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # F1-Score comparison
    f1_scores = [all_results[model]['f1_macro'] for model in models]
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
    print("\n" + "="*60)
    print("DETAILED MODEL COMPARISON")
    print("="*60)
    print(f"{'Model':<20} {'Accuracy':<10} {'F1-Macro':<10} {'F1-Weighted':<12}")
    print("-" * 60)
    for model, results in all_results.items():
        print(f"{model:<20} {results['accuracy']:<10.4f} {results['f1_macro']:<10.4f} {results['f1_weighted']:<12.4f}")
    
    # Step 9: Extract and interpret rules
    print("\n9. Extracting fuzzy rules...")
    rules = anfis_model.get_rules()
    
    print(f"\nTotal rules generated: {len(rules)}")
    print("\nSample fuzzy rules:")
    print("-" * 100)
    for i, rule in enumerate(rules[:10], 1):  # Show first 10 rules
        print(f"{i:2d}. {rule}")
    
    # Step 10: Cross-validation
    print("\n10. Cross-validation analysis...")
    cv_scores = cross_val_score(anfis_model, X_train, y_train, cv=5, scoring='f1_macro')
    print(f"ANFIS Cross-validation F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    print("\n" + "="*80)
    print("IMPROVED DEMO COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    return anfis_model, ensemble_anfis, all_results, rules

def main():
    """Main function to run the improved demo"""
    try:
        anfis_model, ensemble_anfis, results, rules = run_improved_demo()
        
        print("\nKey improvements achieved:")
        print("✓ Enhanced feature engineering with composite scores")
        print("✓ Advanced preprocessing with iterative imputation")
        print("✓ Gaussian membership functions for better granularity")
        print("✓ Adaptive learning rate and rule pruning")
        print("✓ Ensemble methods for improved robustness")
        print("✓ Better class balancing with BorderlineSMOTE")
        print("✓ Advanced feature selection with ensemble methods")
        
        print("\nTo run with real Kaggle data:")
        print("1. Set up your Kaggle API key")
        print("2. Run: python main_pipeline.py")
        
    except Exception as e:
        print(f"Error in improved demo: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
