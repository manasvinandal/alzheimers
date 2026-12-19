"""
Improved ANFIS (Adaptive Neuro-Fuzzy Inference System) Implementation
Enhanced for better accuracy and F1 score with advanced techniques
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from scipy.special import softmax
import warnings
warnings.filterwarnings('ignore')

class ImprovedFuzzySet:
    """Enhanced fuzzy set with Gaussian and triangular membership functions"""
    
    def __init__(self, center, width, membership_type='gaussian', name=""):
        """
        Enhanced membership function parameters:
        center: center of the membership function
        width: width/spread of the membership function
        membership_type: 'gaussian' or 'triangular'
        """
        self.center = center
        self.width = width
        self.membership_type = membership_type
        self.name = name
    
    def membership(self, x):
        """Calculate membership degree for input x"""
        if self.membership_type == 'gaussian':
            return np.exp(-0.5 * ((x - self.center) / self.width) ** 2)
        elif self.membership_type == 'triangular':
            if x <= self.center - self.width or x >= self.center + self.width:
                return 0.0
            elif self.center - self.width < x <= self.center:
                return (x - (self.center - self.width)) / self.width
            else:  # self.center < x < self.center + self.width
                return ((self.center + self.width) - x) / self.width
        else:
            raise ValueError("membership_type must be 'gaussian' or 'triangular'")

class ImprovedFuzzyRule:
    """Enhanced fuzzy rule with confidence and importance"""
    
    def __init__(self, antecedents, consequent, weight=1.0, confidence=1.0):
        """
        antecedents: list of (feature_index, fuzzy_set_index)
        consequent: output class
        weight: rule weight
        confidence: rule confidence (0-1)
        """
        self.antecedents = antecedents
        self.consequent = consequent
        self.weight = weight
        self.confidence = confidence
    
    def firing_strength(self, x, fuzzy_sets):
        """Calculate rule firing strength with confidence"""
        strength = 1.0
        for feature_idx, fuzzy_set_idx in self.antecedents:
            membership = fuzzy_sets[feature_idx][fuzzy_set_idx].membership(x[feature_idx])
            strength *= membership
        return strength * self.weight * self.confidence

class ImprovedANFISClassifier(BaseEstimator, ClassifierMixin):
    """Improved ANFIS Classifier with enhanced architecture and training"""
    
    def __init__(self, n_rules=20, n_epochs=200, learning_rate=0.01, 
                 regularization=0.01, membership_type='gaussian',
                 adaptive_learning=True, rule_pruning=True, verbose=True):
        self.n_rules = n_rules
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.membership_type = membership_type
        self.adaptive_learning = adaptive_learning
        self.rule_pruning = rule_pruning
        self.verbose = verbose
        
        self.fuzzy_sets = []
        self.rules = []
        self.feature_ranges = []
        self.classes_ = None
        self.n_features_ = None
        self.rule_importance = []
        self.training_history = []
        
    def _initialize_fuzzy_sets(self, X):
        """Initialize enhanced fuzzy sets for each feature"""
        self.fuzzy_sets = []
        self.feature_ranges = []
        
        for i in range(self.n_features_):
            feature_data = X[:, i]
            min_val, max_val = feature_data.min(), feature_data.max()
            mean_val, std_val = feature_data.mean(), feature_data.std()
            self.feature_ranges.append((min_val, max_val))
            
            # Create 5 fuzzy sets per feature for better granularity
            feature_fuzzy_sets = []
            
            # Very Low
            center1 = min_val + (max_val - min_val) * 0.1
            width1 = std_val * 0.5
            feature_fuzzy_sets.append(ImprovedFuzzySet(center1, width1, self.membership_type, f"Very_Low_{i}"))
            
            # Low
            center2 = min_val + (max_val - min_val) * 0.3
            width2 = std_val * 0.6
            feature_fuzzy_sets.append(ImprovedFuzzySet(center2, width2, self.membership_type, f"Low_{i}"))
            
            # Medium
            center3 = mean_val
            width3 = std_val * 0.8
            feature_fuzzy_sets.append(ImprovedFuzzySet(center3, width3, self.membership_type, f"Medium_{i}"))
            
            # High
            center4 = min_val + (max_val - min_val) * 0.7
            width4 = std_val * 0.6
            feature_fuzzy_sets.append(ImprovedFuzzySet(center4, width4, self.membership_type, f"High_{i}"))
            
            # Very High
            center5 = min_val + (max_val - min_val) * 0.9
            width5 = std_val * 0.5
            feature_fuzzy_sets.append(ImprovedFuzzySet(center5, width5, self.membership_type, f"Very_High_{i}"))
            
            self.fuzzy_sets.append(feature_fuzzy_sets)
    
    def _generate_enhanced_rules(self, X, y):
        """Generate enhanced fuzzy rules with better pattern recognition"""
        self.rules = []
        
        # Generate rules for each class with different strategies
        for class_label in self.classes_:
            class_data = X[y == class_label]
            
            # Strategy 1: Generate rules based on feature correlations
            n_rules_per_class = self.n_rules // len(self.classes_)
            
            for rule_idx in range(n_rules_per_class):
                # Select features based on importance (variance)
                feature_importance = np.var(class_data, axis=0)
                selected_features = np.random.choice(
                    self.n_features_, 
                    min(3, self.n_features_), 
                    replace=False,
                    p=feature_importance / feature_importance.sum()
                )
                
                antecedents = []
                for feature_idx in selected_features:
                    # Find the best fuzzy set for this feature in this class
                    feature_values = class_data[:, feature_idx]
                    
                    # Use clustering to find optimal fuzzy set
                    best_fuzzy_set = 0
                    best_score = 0
                    
                    for j, fuzzy_set in enumerate(self.fuzzy_sets[feature_idx]):
                        memberships = [fuzzy_set.membership(val) for val in feature_values]
                        score = np.mean(memberships)
                        if score > best_score:
                            best_score = score
                            best_fuzzy_set = j
                    
                    antecedents.append((feature_idx, best_fuzzy_set))
                
                # Calculate rule confidence based on data support
                support = len(class_data) / len(X)
                confidence = min(1.0, support * 2)  # Scale confidence
                
                # Create rule with confidence
                rule = ImprovedFuzzyRule(antecedents, class_label, weight=1.0, confidence=confidence)
                self.rules.append(rule)
    
    def _forward_pass(self, X):
        """Enhanced forward pass with better normalization"""
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        
        # Calculate firing strengths for each rule
        firing_strengths = np.zeros((n_samples, len(self.rules)))
        for i, rule in enumerate(self.rules):
            for j in range(n_samples):
                firing_strengths[j, i] = rule.firing_strength(X[j], self.fuzzy_sets)
        
        # Enhanced normalization with softmax
        if np.sum(firing_strengths) > 0:
            # Use softmax for better normalization
            normalized_strengths = softmax(firing_strengths, axis=1)
        else:
            normalized_strengths = firing_strengths
        
        # Calculate class outputs with weighted aggregation
        class_outputs = np.zeros((n_samples, n_classes))
        for i, rule in enumerate(self.rules):
            class_idx = np.where(self.classes_ == rule.consequent)[0][0]
            class_outputs[:, class_idx] += normalized_strengths[:, i] * rule.confidence
        
        return class_outputs, firing_strengths
    
    def _backward_pass(self, X, y, class_outputs, firing_strengths, epoch):
        """Enhanced backward pass with adaptive learning"""
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        
        # Convert y to one-hot encoding
        y_onehot = np.zeros((n_samples, n_classes))
        for i, class_label in enumerate(y):
            class_idx = np.where(self.classes_ == class_label)[0][0]
            y_onehot[i, class_idx] = 1
        
        # Calculate error
        error = class_outputs - y_onehot
        
        # Adaptive learning rate
        if self.adaptive_learning:
            current_lr = self.learning_rate * (0.9 ** (epoch // 50))
        else:
            current_lr = self.learning_rate
        
        # Update rule weights and confidences
        for i, rule in enumerate(self.rules):
            class_idx = np.where(self.classes_ == rule.consequent)[0][0]
            rule_error = np.mean(error[:, class_idx])
            
            # Update weight
            rule.weight -= current_lr * rule_error
            rule.weight = max(0.1, min(2.0, rule.weight))  # Clamp weights
            
            # Update confidence
            rule.confidence -= current_lr * rule_error * 0.1
            rule.confidence = max(0.1, min(1.0, rule.confidence))  # Clamp confidence
    
    def _prune_rules(self, X, y, threshold=0.1):
        """Prune rules with low importance"""
        if not self.rule_pruning:
            return
        
        # Calculate rule importance
        rule_importance = []
        for rule in self.rules:
            importance = 0
            for i in range(len(X)):
                firing_strength = rule.firing_strength(X[i], self.fuzzy_sets)
                if y[i] == rule.consequent:
                    importance += firing_strength
            rule_importance.append(importance)
        
        # Normalize importance
        if max(rule_importance) > 0:
            rule_importance = np.array(rule_importance) / max(rule_importance)
        
        # Keep only important rules
        important_rules = []
        for i, rule in enumerate(self.rules):
            if rule_importance[i] > threshold:
                important_rules.append(rule)
        
        self.rules = important_rules
        if self.verbose:
            print(f"Pruned rules: {len(self.rules)} remaining (threshold: {threshold})")
    
    def fit(self, X, y):
        """Enhanced training with better optimization"""
        X = np.array(X)
        y = np.array(y)
        
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        
        if self.verbose:
            print(f"Training Improved ANFIS with {self.n_rules} rules for {len(self.classes_)} classes")
        
        # Initialize fuzzy sets
        self._initialize_fuzzy_sets(X)
        
        # Generate initial rules
        self._generate_enhanced_rules(X, y)
        
        # Training loop with early stopping
        best_loss = float('inf')
        patience = 20
        patience_counter = 0
        
        for epoch in range(self.n_epochs):
            # Forward pass
            class_outputs, firing_strengths = self._forward_pass(X)
            
            # Calculate loss with regularization
            y_onehot = np.zeros((len(y), len(self.classes_)))
            for i, class_label in enumerate(y):
                class_idx = np.where(self.classes_ == class_label)[0][0]
                y_onehot[i, class_idx] = 1
            
            mse_loss = np.mean((class_outputs - y_onehot) ** 2)
            reg_loss = self.regularization * sum(rule.weight ** 2 for rule in self.rules)
            total_loss = mse_loss + reg_loss
            
            # Backward pass
            self._backward_pass(X, y, class_outputs, firing_strengths, epoch)
            
            # Store training history
            self.training_history.append(total_loss)
            
            # Early stopping
            if total_loss < best_loss:
                best_loss = total_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                if self.verbose:
                    print(f"Early stopping at epoch {epoch}")
                break
            
            if self.verbose and epoch % 20 == 0:
                print(f"Epoch {epoch}, Loss: {total_loss:.4f}")
        
        # Prune rules
        self._prune_rules(X, y)
        
        return self
    
    def predict(self, X):
        """Make predictions with confidence"""
        X = np.array(X)
        class_outputs, _ = self._forward_pass(X)
        predictions = self.classes_[np.argmax(class_outputs, axis=1)]
        return predictions
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        X = np.array(X)
        class_outputs, _ = self._forward_pass(X)
        # Normalize to probabilities
        proba = class_outputs / (class_outputs.sum(axis=1, keepdims=True) + 1e-8)
        return proba
    
    def get_rules(self):
        """Get human-readable fuzzy rules with confidence"""
        rule_descriptions = []
        
        for i, rule in enumerate(self.rules):
            antecedents_str = []
            for feature_idx, fuzzy_set_idx in rule.antecedents:
                fuzzy_set_name = self.fuzzy_sets[feature_idx][fuzzy_set_idx].name
                antecedents_str.append(f"Feature_{feature_idx} is {fuzzy_set_name}")
            
            rule_str = f"Rule {i+1}: IF {' AND '.join(antecedents_str)} THEN Class = {rule.consequent} (Weight: {rule.weight:.3f}, Confidence: {rule.confidence:.3f})"
            rule_descriptions.append(rule_str)
        
        return rule_descriptions
    
    def plot_training_history(self):
        """Plot training history"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.training_history)
        plt.title('ANFIS Training History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_membership_functions(self, feature_names=None):
        """Plot enhanced membership functions"""
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(self.n_features_)]
        
        n_features = min(self.n_features_, 6)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for i in range(n_features):
            min_val, max_val = self.feature_ranges[i]
            x = np.linspace(min_val, max_val, 100)
            
            for j, fuzzy_set in enumerate(self.fuzzy_sets[i]):
                y = [fuzzy_set.membership(val) for val in x]
                axes[i].plot(x, y, label=fuzzy_set.name, linewidth=2)
            
            axes[i].set_title(f'Membership Functions - {feature_names[i]}')
            axes[i].set_xlabel('Value')
            axes[i].set_ylabel('Membership Degree')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def evaluate_model(self, X_test, y_test, feature_names=None):
        """Enhanced model evaluation with F1 score"""
        y_pred = self.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        print(f"Improved ANFIS Model Performance:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score (Macro): {f1_macro:.4f}")
        print(f"F1-Score (Weighted): {f1_weighted:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.classes_, yticklabels=self.classes_)
        plt.title('Improved ANFIS Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()
        
        return accuracy, f1_macro, f1_weighted

class EnsembleANFIS:
    """Ensemble of ANFIS models for improved performance"""
    
    def __init__(self, n_models=5, **anfis_params):
        self.n_models = n_models
        self.anfis_params = anfis_params
        self.models = []
        self.weights = []
    
    def fit(self, X, y):
        """Train ensemble of ANFIS models"""
        from sklearn.model_selection import train_test_split
        
        for i in range(self.n_models):
            print(f"Training ANFIS model {i+1}/{self.n_models}")
            
            # Create bootstrap sample
            n_samples = len(X)
            bootstrap_indices = np.random.choice(n_samples, n_samples, replace=True)
            X_bootstrap = X.iloc[bootstrap_indices] if hasattr(X, 'iloc') else X[bootstrap_indices]
            y_bootstrap = y.iloc[bootstrap_indices] if hasattr(y, 'iloc') else y[bootstrap_indices]
            
            # Train model
            model = ImprovedANFISClassifier(**self.anfis_params, verbose=False)
            model.fit(X_bootstrap, y_bootstrap)
            self.models.append(model)
            
            # Calculate model weight based on performance
            y_pred = model.predict(X)
            accuracy = accuracy_score(y, y_pred)
            self.weights.append(accuracy)
        
        # Normalize weights
        self.weights = np.array(self.weights)
        self.weights = self.weights / self.weights.sum()
        
        print(f"Ensemble weights: {self.weights}")
    
    def predict(self, X):
        """Make ensemble predictions"""
        predictions = []
        
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        # Weighted voting
        ensemble_pred = []
        for i in range(len(X)):
            votes = {}
            for j, model_pred in enumerate(predictions):
                pred_class = model_pred[i]
                votes[pred_class] = votes.get(pred_class, 0) + self.weights[j]
            
            # Select class with highest weighted vote
            best_class = max(votes, key=votes.get)
            ensemble_pred.append(best_class)
        
        return np.array(ensemble_pred)
    
    def predict_proba(self, X):
        """Make ensemble probability predictions"""
        probas = []
        
        for model in self.models:
            proba = model.predict_proba(X)
            probas.append(proba)
        
        # Weighted average of probabilities
        ensemble_proba = np.zeros_like(probas[0])
        for i, proba in enumerate(probas):
            ensemble_proba += self.weights[i] * proba
        
        return ensemble_proba

def main():
    """Example usage of improved ANFIS"""
    print("Improved ANFIS Model for Alzheimer's Disease Classification")
    print("Enhanced with better architecture, training, and ensemble methods")

if __name__ == "__main__":
    main()
