"""
Enhanced Ensemble System for Maximum ANFIS Accuracy
Implements sophisticated ensemble methods combining multiple ANFIS models
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize
from scipy.special import softmax
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from enhanced_anfis import EnhancedANFISClassifier

class AdvancedEnsembleANFIS(BaseEstimator, ClassifierMixin):
    """Advanced ensemble of ANFIS models with sophisticated voting"""
    
    def __init__(self, n_models=10, n_rules=80, n_epochs=500, learning_rate=0.01,
                 diversity_ratio=0.7, voting_method='weighted_soft', 
                 stacking_layer=True, meta_learner='rf', verbose=True):
        self.n_models = n_models
        self.n_rules = n_rules
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.diversity_ratio = diversity_ratio
        self.voting_method = voting_method
        self.stacking_layer = stacking_layer
        self.meta_learner = meta_learner
        self.verbose = verbose
        
        self.models = []
        self.model_weights = []
        self.meta_model = None
        self.scaler = RobustScaler()
        self.feature_selectors = []
        self.classes_ = None
        
    def _create_diverse_models(self, X, y):
        """Create diverse ANFIS models with different configurations"""
        models = []
        
        # Different membership types
        membership_types = ['gaussian', 'bell', 'sigmoid', 'triangular', 'trapezoidal']
        
        # Different rule generation methods
        rule_generations = ['evolutionary', 'genetic', 'enhanced']
        
        # Different feature selection strategies
        feature_selections = [True, False]
        
        for i in range(self.n_models):
            # Create diverse configurations
            membership_type = membership_types[i % len(membership_types)]
            rule_generation = rule_generations[i % len(rule_generations)]
            feature_selection = feature_selections[i % len(feature_selections)]
            
            # Vary learning rate and regularization
            lr = self.learning_rate * np.random.uniform(0.5, 1.5)
            reg = np.random.uniform(0.0001, 0.01)
            
            # Create model with diversity
            model = EnhancedANFISClassifier(
                n_rules=self.n_rules,
                n_epochs=self.n_epochs,
                learning_rate=lr,
                regularization=reg,
                membership_type=membership_type,
                rule_generation=rule_generation,
                feature_selection=feature_selection,
                adaptive_learning=True,
                rule_pruning=True,
                verbose=False
            )
            
            models.append(model)
            
            if self.verbose:
                print(f"Created model {i+1}: {membership_type}, {rule_generation}, lr={lr:.4f}")
        
        return models
    
    def _bootstrap_sample(self, X, y, ratio=0.8):
        """Create bootstrap sample for diversity"""
        n_samples = len(X)
        n_bootstrap = int(n_samples * ratio)
        
        indices = np.random.choice(n_samples, n_bootstrap, replace=True)
        return X[indices], y[indices]
    
    def _feature_subsample(self, X, ratio=0.7):
        """Create feature subsample for diversity"""
        n_features = X.shape[1]
        n_subset = int(n_features * ratio)
        
        selected_features = np.random.choice(n_features, n_subset, replace=False)
        return X[:, selected_features], selected_features
    
    def fit(self, X, y):
        """Train the ensemble with diversity and stacking"""
        X = np.array(X)
        y = np.array(y)
        
        self.classes_ = np.unique(y)
        
        if self.verbose:
            print(f"Training Advanced Ensemble ANFIS with {self.n_models} models")
            print(f"Classes: {self.classes_}")
        
        # Create diverse models
        self.models = self._create_diverse_models(X, y)
        
        # Train each model with different data subsets
        model_predictions = []
        
        for i, model in enumerate(self.models):
            if self.verbose:
                print(f"Training model {i+1}/{self.n_models}")
            
            # Create bootstrap sample
            X_boot, y_boot = self._bootstrap_sample(X, y, self.diversity_ratio)
            
            # Train model
            model.fit(X_boot, y_boot)
            
            # Get predictions for stacking
            if self.stacking_layer:
                # Use cross-validation for stacking
                kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42+i)
                fold_predictions = np.zeros((len(X), len(self.classes_)))
                
                for train_idx, val_idx in kf.split(X, y):
                    X_train_fold, X_val_fold = X[train_idx], X[val_idx]
                    y_train_fold = y[train_idx]
                    
                    # Create bootstrap sample for this fold
                    X_boot_fold, y_boot_fold = self._bootstrap_sample(X_train_fold, y_train_fold)
                    
                    # Train on fold
                    fold_model = EnhancedANFISClassifier(
                        n_rules=self.n_rules,
                        n_epochs=self.n_epochs // 2,  # Reduced for speed
                        learning_rate=self.learning_rate,
                        membership_type=model.membership_type,
                        rule_generation=model.rule_generation,
                        feature_selection=model.feature_selection,
                        verbose=False
                    )
                    fold_model.fit(X_boot_fold, y_boot_fold)
                    
                    # Predict on validation set
                    fold_pred = fold_model.predict_proba(X_val_fold)
                    fold_predictions[val_idx] = fold_pred
                
                model_predictions.append(fold_predictions)
        
        # Train meta-learner for stacking
        if self.stacking_layer and model_predictions:
            if self.verbose:
                print("Training meta-learner...")
            
            # Combine predictions
            X_meta = np.concatenate(model_predictions, axis=1)
            
            # Train meta-learner
            if self.meta_learner == 'rf':
                self.meta_model = RandomForestClassifier(n_estimators=100, random_state=42)
            elif self.meta_learner == 'gb':
                self.meta_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
            elif self.meta_learner == 'svm':
                self.meta_model = SVC(probability=True, random_state=42)
            elif self.meta_learner == 'lr':
                self.meta_model = LogisticRegression(random_state=42, max_iter=1000)
            else:
                self.meta_model = RandomForestClassifier(n_estimators=100, random_state=42)
            
            self.meta_model.fit(X_meta, y)
        
        # Calculate model weights based on performance
        self._calculate_model_weights(X, y)
        
        if self.verbose:
            print("Ensemble training completed!")
        
        return self
    
    def _calculate_model_weights(self, X, y):
        """Calculate weights for each model based on performance"""
        weights = []
        
        for model in self.models:
            try:
                # Get predictions
                y_pred = model.predict(X)
                accuracy = accuracy_score(y, y_pred)
                f1 = f1_score(y, y_pred, average='weighted')
                
                # Combined score
                score = 0.6 * accuracy + 0.4 * f1
                weights.append(score)
            except:
                weights.append(0.1)  # Default low weight
        
        # Normalize weights
        total_weight = sum(weights)
        if total_weight > 0:
            self.model_weights = [w / total_weight for w in weights]
        else:
            self.model_weights = [1.0 / len(weights)] * len(weights)
        
        if self.verbose:
            print(f"Model weights: {[f'{w:.3f}' for w in self.model_weights]}")
    
    def predict(self, X):
        """Make ensemble predictions"""
        X = np.array(X)
        
        if self.voting_method == 'hard':
            return self._hard_voting(X)
        elif self.voting_method == 'soft':
            return self._soft_voting(X)
        elif self.voting_method == 'weighted_soft':
            return self._weighted_soft_voting(X)
        elif self.voting_method == 'stacking' and self.stacking_layer:
            return self._stacking_predict(X)
        else:
            return self._weighted_soft_voting(X)
    
    def _hard_voting(self, X):
        """Hard voting ensemble"""
        predictions = []
        
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        # Majority voting
        predictions = np.array(predictions)
        final_predictions = []
        
        for i in range(len(X)):
            votes = predictions[:, i]
            unique, counts = np.unique(votes, return_counts=True)
            winner = unique[np.argmax(counts)]
            final_predictions.append(winner)
        
        return np.array(final_predictions)
    
    def _soft_voting(self, X):
        """Soft voting ensemble"""
        probabilities = []
        
        for model in self.models:
            proba = model.predict_proba(X)
            probabilities.append(proba)
        
        # Average probabilities
        avg_proba = np.mean(probabilities, axis=0)
        predictions = self.classes_[np.argmax(avg_proba, axis=1)]
        
        return predictions
    
    def _weighted_soft_voting(self, X):
        """Weighted soft voting ensemble"""
        probabilities = []
        
        for model, weight in zip(self.models, self.model_weights):
            proba = model.predict_proba(X)
            weighted_proba = proba * weight
            probabilities.append(weighted_proba)
        
        # Weighted average probabilities
        avg_proba = np.sum(probabilities, axis=0)
        predictions = self.classes_[np.argmax(avg_proba, axis=1)]
        
        return predictions
    
    def _stacking_predict(self, X):
        """Stacking ensemble prediction"""
        if self.meta_model is None:
            return self._weighted_soft_voting(X)
        
        # Get base model predictions
        base_predictions = []
        for model in self.models:
            proba = model.predict_proba(X)
            base_predictions.append(proba)
        
        # Combine predictions
        X_meta = np.concatenate(base_predictions, axis=1)
        
        # Meta-learner prediction
        predictions = self.meta_model.predict(X_meta)
        
        return predictions
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        X = np.array(X)
        
        if self.voting_method == 'stacking' and self.stacking_layer and self.meta_model is not None:
            # Use meta-learner probabilities
            base_predictions = []
            for model in self.models:
                proba = model.predict_proba(X)
                base_predictions.append(proba)
            
            X_meta = np.concatenate(base_predictions, axis=1)
            return self.meta_model.predict_proba(X_meta)
        else:
            # Use weighted soft voting
            probabilities = []
            
            for model, weight in zip(self.models, self.model_weights):
                proba = model.predict_proba(X)
                weighted_proba = proba * weight
                probabilities.append(weighted_proba)
            
            # Weighted average probabilities
            avg_proba = np.sum(probabilities, axis=0)
            return avg_proba
    
    def evaluate_ensemble(self, X_test, y_test):
        """Evaluate ensemble performance"""
        y_pred = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        print(f"Advanced Ensemble ANFIS Performance:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score (Macro): {f1_macro:.4f}")
        print(f"F1-Score (Weighted): {f1_weighted:.4f}")
        
        return accuracy, f1_macro, f1_weighted
    
    def get_ensemble_info(self):
        """Get information about the ensemble"""
        info = {
            'n_models': len(self.models),
            'voting_method': self.voting_method,
            'stacking_layer': self.stacking_layer,
            'model_weights': self.model_weights,
            'classes': self.classes_
        }
        
        return info

class HybridEnsemble(BaseEstimator, ClassifierMixin):
    """Hybrid ensemble combining ANFIS with traditional ML models"""
    
    def __init__(self, n_anfis_models=5, include_traditional=True, verbose=True):
        self.n_anfis_models = n_anfis_models
        self.include_traditional = include_traditional
        self.verbose = verbose
        
        self.anfis_models = []
        self.traditional_models = []
        self.model_weights = []
        self.classes_ = None
        
    def fit(self, X, y):
        """Train hybrid ensemble"""
        X = np.array(X)
        y = np.array(y)
        
        self.classes_ = np.unique(y)
        
        if self.verbose:
            print("Training Hybrid Ensemble...")
        
        # Train ANFIS models
        for i in range(self.n_anfis_models):
            if self.verbose:
                print(f"Training ANFIS model {i+1}/{self.n_anfis_models}")
            
            model = EnhancedANFISClassifier(
                n_rules=60,
                n_epochs=300,
                learning_rate=0.01,
                membership_type=np.random.choice(['gaussian', 'bell', 'sigmoid']),
                rule_generation='evolutionary',
                feature_selection=True,
                verbose=False
            )
            
            model.fit(X, y)
            self.anfis_models.append(model)
        
        # Train traditional models
        if self.include_traditional:
            if self.verbose:
                print("Training traditional models...")
            
            traditional_models = {
                'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
                'SVM': SVC(probability=True, random_state=42),
                'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
            }
            
            for name, model in traditional_models.items():
                if self.verbose:
                    print(f"Training {name}...")
                model.fit(X, y)
                self.traditional_models.append((name, model))
        
        # Calculate weights
        self._calculate_weights(X, y)
        
        if self.verbose:
            print("Hybrid ensemble training completed!")
        
        return self
    
    def _calculate_weights(self, X, y):
        """Calculate weights for all models"""
        weights = []
        
        # ANFIS model weights
        for model in self.anfis_models:
            y_pred = model.predict(X)
            accuracy = accuracy_score(y, y_pred)
            f1 = f1_score(y, y_pred, average='weighted')
            score = 0.6 * accuracy + 0.4 * f1
            weights.append(score)
        
        # Traditional model weights
        for name, model in self.traditional_models:
            y_pred = model.predict(X)
            accuracy = accuracy_score(y, y_pred)
            f1 = f1_score(y, y_pred, average='weighted')
            score = 0.6 * accuracy + 0.4 * f1
            weights.append(score)
        
        # Normalize weights
        total_weight = sum(weights)
        if total_weight > 0:
            self.model_weights = [w / total_weight for w in weights]
        else:
            self.model_weights = [1.0 / len(weights)] * len(weights)
        
        if self.verbose:
            print(f"Model weights: {[f'{w:.3f}' for w in self.model_weights]}")
    
    def predict(self, X):
        """Make hybrid ensemble predictions"""
        X = np.array(X)
        
        all_probabilities = []
        
        # Get ANFIS predictions
        for model in self.anfis_models:
            proba = model.predict_proba(X)
            all_probabilities.append(proba)
        
        # Get traditional model predictions
        for name, model in self.traditional_models:
            proba = model.predict_proba(X)
            all_probabilities.append(proba)
        
        # Weighted average
        weighted_proba = np.zeros((len(X), len(self.classes_)))
        for proba, weight in zip(all_probabilities, self.model_weights):
            weighted_proba += proba * weight
        
        predictions = self.classes_[np.argmax(weighted_proba, axis=1)]
        return predictions
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        X = np.array(X)
        
        all_probabilities = []
        
        # Get ANFIS predictions
        for model in self.anfis_models:
            proba = model.predict_proba(X)
            all_probabilities.append(proba)
        
        # Get traditional model predictions
        for name, model in self.traditional_models:
            proba = model.predict_proba(X)
            all_probabilities.append(proba)
        
        # Weighted average
        weighted_proba = np.zeros((len(X), len(self.classes_)))
        for proba, weight in zip(all_probabilities, self.model_weights):
            weighted_proba += proba * weight
        
        return weighted_proba
    
    def evaluate_hybrid(self, X_test, y_test):
        """Evaluate hybrid ensemble performance"""
        y_pred = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        print(f"Hybrid Ensemble Performance:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score (Macro): {f1_macro:.4f}")
        print(f"F1-Score (Weighted): {f1_weighted:.4f}")
        
        return accuracy, f1_macro, f1_weighted

def main():
    """Example usage of enhanced ensemble methods"""
    print("Enhanced Ensemble ANFIS for Maximum Accuracy")
    print("Includes Advanced Ensemble and Hybrid methods")

if __name__ == "__main__":
    main()
