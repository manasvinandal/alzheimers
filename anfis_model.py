"""
ANFIS (Adaptive Neuro-Fuzzy Inference System) Implementation for Alzheimer's Disease Classification
Implements fuzzy logic rules and neural network training for interpretable classification
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

class FuzzySet:
    """Fuzzy set with triangular membership function"""
    
    def __init__(self, a, b, c, name=""):
        """
        Triangular membership function parameters:
        a: left boundary
        b: peak (membership = 1)
        c: right boundary
        """
        self.a = a
        self.b = b
        self.c = c
        self.name = name
    
    def membership(self, x):
        """Calculate membership degree for input x"""
        if x <= self.a or x >= self.c:
            return 0.0
        elif self.a < x <= self.b:
            return (x - self.a) / (self.b - self.a)
        else:  # self.b < x < self.c
            return (self.c - x) / (self.c - self.b)

class FuzzyRule:
    """Fuzzy rule for ANFIS"""
    
    def __init__(self, antecedents, consequent, weight=1.0):
        """
        antecedents: list of (feature_index, fuzzy_set_index)
        consequent: output class
        weight: rule weight
        """
        self.antecedents = antecedents
        self.consequent = consequent
        self.weight = weight
    
    def firing_strength(self, x, fuzzy_sets):
        """Calculate rule firing strength"""
        strength = 1.0
        for feature_idx, fuzzy_set_idx in self.antecedents:
            membership = fuzzy_sets[feature_idx][fuzzy_set_idx].membership(x[feature_idx])
            strength *= membership
        return strength * self.weight

class ANFISClassifier(BaseEstimator, ClassifierMixin):
    """ANFIS Classifier for Alzheimer's Disease Classification"""
    
    def __init__(self, n_rules=5, n_epochs=100, learning_rate=0.01, 
                 regularization=0.01, verbose=True):
        self.n_rules = n_rules
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.verbose = verbose
        
        self.fuzzy_sets = []
        self.rules = []
        self.feature_ranges = []
        self.classes_ = None
        self.n_features_ = None
        
    def _initialize_fuzzy_sets(self, X):
        """Initialize fuzzy sets for each feature"""
        self.fuzzy_sets = []
        self.feature_ranges = []
        
        for i in range(self.n_features_):
            feature_data = X[:, i]
            min_val, max_val = feature_data.min(), feature_data.max()
            self.feature_ranges.append((min_val, max_val))
            
            # Create 3 fuzzy sets per feature: Low, Medium, High
            range_size = max_val - min_val
            a = min_val
            b = min_val + range_size * 0.5
            c = max_val
            
            feature_fuzzy_sets = [
                FuzzySet(a, a, b, f"Low_{i}"),
                FuzzySet(a, b, c, f"Medium_{i}"),
                FuzzySet(b, c, c, f"High_{i}")
            ]
            self.fuzzy_sets.append(feature_fuzzy_sets)
    
    def _generate_rules(self, X, y):
        """Generate fuzzy rules based on data patterns"""
        self.rules = []
        
        # Generate rules for each class
        for class_label in self.classes_:
            class_data = X[y == class_label]
            
            # Create rules based on feature patterns
            for _ in range(self.n_rules // len(self.classes_)):
                # Randomly select features for this rule
                n_antecedents = min(3, self.n_features_)
                selected_features = np.random.choice(self.n_features_, n_antecedents, replace=False)
                
                antecedents = []
                for feature_idx in selected_features:
                    # Find the best fuzzy set for this feature in this class
                    feature_values = class_data[:, feature_idx]
                    mean_val = np.mean(feature_values)
                    
                    # Determine which fuzzy set this mean belongs to
                    fuzzy_set_idx = 0
                    for j, fuzzy_set in enumerate(self.fuzzy_sets[feature_idx]):
                        if fuzzy_set.membership(mean_val) > 0.5:
                            fuzzy_set_idx = j
                            break
                    
                    antecedents.append((feature_idx, fuzzy_set_idx))
                
                # Create rule
                rule = FuzzyRule(antecedents, class_label)
                self.rules.append(rule)
    
    def _forward_pass(self, X):
        """Forward pass through ANFIS"""
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        
        # Calculate firing strengths for each rule
        firing_strengths = np.zeros((n_samples, len(self.rules)))
        for i, rule in enumerate(self.rules):
            for j in range(n_samples):
                firing_strengths[j, i] = rule.firing_strength(X[j], self.fuzzy_sets)
        
        # Normalize firing strengths
        normalized_strengths = firing_strengths / (firing_strengths.sum(axis=1, keepdims=True) + 1e-8)
        
        # Calculate class outputs
        class_outputs = np.zeros((n_samples, n_classes))
        for i, rule in enumerate(self.rules):
            class_idx = np.where(self.classes_ == rule.consequent)[0][0]
            class_outputs[:, class_idx] += normalized_strengths[:, i]
        
        return class_outputs, firing_strengths
    
    def _backward_pass(self, X, y, class_outputs, firing_strengths):
        """Backward pass for parameter updates"""
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        
        # Convert y to one-hot encoding
        y_onehot = np.zeros((n_samples, n_classes))
        for i, class_label in enumerate(y):
            class_idx = np.where(self.classes_ == class_label)[0][0]
            y_onehot[i, class_idx] = 1
        
        # Calculate error
        error = class_outputs - y_onehot
        
        # Update rule weights (simplified gradient descent)
        for i, rule in enumerate(self.rules):
            rule_error = np.mean(error[:, np.where(self.classes_ == rule.consequent)[0][0]])
            rule.weight -= self.learning_rate * rule_error
            rule.weight = max(0.1, rule.weight)  # Keep weights positive
    
    def fit(self, X, y):
        """Train the ANFIS model"""
        X = np.array(X)
        y = np.array(y)
        
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        
        if self.verbose:
            print(f"Training ANFIS with {self.n_rules} rules for {len(self.classes_)} classes")
        
        # Initialize fuzzy sets
        self._initialize_fuzzy_sets(X)
        
        # Generate initial rules
        self._generate_rules(X, y)
        
        # Training loop
        for epoch in range(self.n_epochs):
            # Forward pass
            class_outputs, firing_strengths = self._forward_pass(X)
            
            # Calculate loss
            y_onehot = np.zeros((len(y), len(self.classes_)))
            for i, class_label in enumerate(y):
                class_idx = np.where(self.classes_ == class_label)[0][0]
                y_onehot[i, class_idx] = 1
            
            loss = np.mean((class_outputs - y_onehot) ** 2)
            
            # Backward pass
            self._backward_pass(X, y, class_outputs, firing_strengths)
            
            if self.verbose and epoch % 20 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")
        
        return self
    
    def predict(self, X):
        """Make predictions"""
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
        """Get human-readable fuzzy rules"""
        rule_descriptions = []
        
        for i, rule in enumerate(self.rules):
            antecedents_str = []
            for feature_idx, fuzzy_set_idx in rule.antecedents:
                fuzzy_set_name = self.fuzzy_sets[feature_idx][fuzzy_set_idx].name
                antecedents_str.append(f"Feature_{feature_idx} is {fuzzy_set_name}")
            
            rule_str = f"Rule {i+1}: IF {' AND '.join(antecedents_str)} THEN Class = {rule.consequent} (Weight: {rule.weight:.3f})"
            rule_descriptions.append(rule_str)
        
        return rule_descriptions
    
    def plot_membership_functions(self, feature_names=None):
        """Plot membership functions for all features"""
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(self.n_features_)]
        
        n_features = min(self.n_features_, 6)  # Plot max 6 features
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
        """Evaluate model performance"""
        y_pred = self.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"ANFIS Model Performance:")
        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.classes_, yticklabels=self.classes_)
        plt.title('ANFIS Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()
        
        # Print rules
        print("\nFuzzy Rules:")
        rules = self.get_rules()
        for rule in rules[:10]:  # Show first 10 rules
            print(rule)
        
        return accuracy

class BaselineClassifier:
    """Baseline classifiers for comparison"""
    
    def __init__(self):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.linear_model import LogisticRegression
        
        self.models = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'SVM': SVC(random_state=42, probability=True),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
        }
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """Train and evaluate all baseline models"""
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = accuracy
            print(f"{name} Accuracy: {accuracy:.4f}")
        
        return results

def main():
    """Example usage"""
    print("ANFIS Model for Alzheimer's Disease Classification")
    print("Use ANFISClassifier() to create and train the model")

if __name__ == "__main__":
    main()
