"""
Advanced ANFIS Implementation for High Accuracy (Target: 0.8890)
Implements sophisticated techniques for maximum performance
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from scipy.special import softmax
import warnings
warnings.filterwarnings('ignore')

class AdvancedFuzzySet:
    """Advanced fuzzy set with multiple membership functions"""
    
    def __init__(self, center, width, membership_type='gaussian', name=""):
        self.center = center
        self.width = width
        self.membership_type = membership_type
        self.name = name
    
    def membership(self, x):
        """Calculate membership degree for input x"""
        if self.membership_type == 'gaussian':
            return np.exp(-0.5 * ((x - self.center) / self.width) ** 2)
        elif self.membership_type == 'bell':
            return 1 / (1 + ((x - self.center) / self.width) ** 4)
        elif self.membership_type == 'sigmoid':
            return 1 / (1 + np.exp(-(x - self.center) / self.width))
        elif self.membership_type == 'triangular':
            if x <= self.center - self.width or x >= self.center + self.width:
                return 0.0
            elif self.center - self.width < x <= self.center:
                return (x - (self.center - self.width)) / self.width
            else:
                return ((self.center + self.width) - x) / self.width
        else:
            raise ValueError("membership_type must be 'gaussian', 'bell', 'sigmoid', or 'triangular'")

class AdvancedFuzzyRule:
    """Advanced fuzzy rule with multiple antecedents and sophisticated aggregation"""
    
    def __init__(self, antecedents, consequent, weight=1.0, confidence=1.0, rule_type='and'):
        self.antecedents = antecedents
        self.consequent = consequent
        self.weight = weight
        self.confidence = confidence
        self.rule_type = rule_type  # 'and', 'or', 'weighted_and'
    
    def firing_strength(self, x, fuzzy_sets):
        """Calculate rule firing strength with advanced aggregation"""
        if not self.antecedents:
            return 0.0
        
        memberships = []
        for feature_idx, fuzzy_set_idx in self.antecedents:
            membership = fuzzy_sets[feature_idx][fuzzy_set_idx].membership(x[feature_idx])
            memberships.append(membership)
        
        if self.rule_type == 'and':
            # Minimum (AND operation)
            strength = min(memberships)
        elif self.rule_type == 'or':
            # Maximum (OR operation)
            strength = max(memberships)
        elif self.rule_type == 'weighted_and':
            # Weighted average
            weights = np.ones(len(memberships)) / len(memberships)
            strength = np.average(memberships, weights=weights)
        elif self.rule_type == 'product':
            # Product of memberships
            strength = np.prod(memberships)
        else:
            strength = min(memberships)  # Default to AND
        
        return strength * self.weight * self.confidence

class AdvancedANFISClassifier(BaseEstimator, ClassifierMixin):
    """Advanced ANFIS Classifier optimized for high accuracy"""
    
    def __init__(self, n_rules=50, n_epochs=500, learning_rate=0.005, 
                 regularization=0.001, membership_type='gaussian',
                 adaptive_learning=True, rule_pruning=True, 
                 rule_generation='genetic', verbose=True):
        self.n_rules = n_rules
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.membership_type = membership_type
        self.adaptive_learning = adaptive_learning
        self.rule_pruning = rule_pruning
        self.rule_generation = rule_generation
        self.verbose = verbose
        
        self.fuzzy_sets = []
        self.rules = []
        self.feature_ranges = []
        self.classes_ = None
        self.n_features_ = None
        self.rule_importance = []
        self.training_history = []
        self.best_weights = None
        
    def _initialize_advanced_fuzzy_sets(self, X):
        """Initialize advanced fuzzy sets with multiple membership types"""
        self.fuzzy_sets = []
        self.feature_ranges = []
        
        for i in range(self.n_features_):
            feature_data = X[:, i]
            min_val, max_val = feature_data.min(), feature_data.max()
            mean_val, std_val = feature_data.mean(), feature_data.std()
            self.feature_ranges.append((min_val, max_val))
            
            # Create 7 fuzzy sets per feature for maximum granularity
            feature_fuzzy_sets = []
            
            # Very Low
            center1 = min_val + (max_val - min_val) * 0.05
            width1 = std_val * 0.3
            feature_fuzzy_sets.append(AdvancedFuzzySet(center1, width1, self.membership_type, f"Very_Low_{i}"))
            
            # Low
            center2 = min_val + (max_val - min_val) * 0.2
            width2 = std_val * 0.4
            feature_fuzzy_sets.append(AdvancedFuzzySet(center2, width2, self.membership_type, f"Low_{i}"))
            
            # Medium-Low
            center3 = min_val + (max_val - min_val) * 0.35
            width3 = std_val * 0.5
            feature_fuzzy_sets.append(AdvancedFuzzySet(center3, width3, self.membership_type, f"Medium_Low_{i}"))
            
            # Medium
            center4 = mean_val
            width4 = std_val * 0.6
            feature_fuzzy_sets.append(AdvancedFuzzySet(center4, width4, self.membership_type, f"Medium_{i}"))
            
            # Medium-High
            center5 = min_val + (max_val - min_val) * 0.65
            width5 = std_val * 0.5
            feature_fuzzy_sets.append(AdvancedFuzzySet(center5, width5, self.membership_type, f"Medium_High_{i}"))
            
            # High
            center6 = min_val + (max_val - min_val) * 0.8
            width6 = std_val * 0.4
            feature_fuzzy_sets.append(AdvancedFuzzySet(center6, width6, self.membership_type, f"High_{i}"))
            
            # Very High
            center7 = min_val + (max_val - min_val) * 0.95
            width7 = std_val * 0.3
            feature_fuzzy_sets.append(AdvancedFuzzySet(center7, width7, self.membership_type, f"Very_High_{i}"))
            
            self.fuzzy_sets.append(feature_fuzzy_sets)
    
    def _generate_genetic_rules(self, X, y):
        """Generate rules using genetic algorithm approach"""
        self.rules = []
        
        # Initialize population of rules
        population_size = self.n_rules * 2
        population = []
        
        for _ in range(population_size):
            # Random rule
            n_antecedents = np.random.randint(1, min(4, self.n_features_))
            selected_features = np.random.choice(self.n_features_, n_antecedents, replace=False)
            
            antecedents = []
            for feature_idx in selected_features:
                fuzzy_set_idx = np.random.randint(0, len(self.fuzzy_sets[feature_idx]))
                antecedents.append((feature_idx, fuzzy_set_idx))
            
            # Assign to class based on data patterns
            class_label = np.random.choice(self.classes_)
            rule = AdvancedFuzzyRule(antecedents, class_label, weight=1.0, confidence=0.5)
            population.append(rule)
        
        # Evaluate fitness and select best rules
        fitness_scores = []
        for rule in population:
            fitness = self._evaluate_rule_fitness(rule, X, y)
            fitness_scores.append(fitness)
        
        # Select top rules
        sorted_indices = np.argsort(fitness_scores)[::-1]
        for i in range(self.n_rules):
            if i < len(sorted_indices):
                self.rules.append(population[sorted_indices[i]])
    
    def _evaluate_rule_fitness(self, rule, X, y):
        """Evaluate fitness of a rule"""
        correct_predictions = 0
        total_predictions = 0
        
        for i in range(len(X)):
            firing_strength = rule.firing_strength(X[i], self.fuzzy_sets)
            if firing_strength > 0.1:  # Threshold for rule activation
                total_predictions += 1
                if y[i] == rule.consequent:
                    correct_predictions += 1
        
        if total_predictions == 0:
            return 0.0
        
        accuracy = correct_predictions / total_predictions
        coverage = total_predictions / len(X)
        
        # Fitness combines accuracy and coverage
        fitness = 0.7 * accuracy + 0.3 * coverage
        return fitness
    
    def _generate_enhanced_rules(self, X, y):
        """Generate enhanced rules using multiple strategies"""
        if self.rule_generation == 'genetic':
            self._generate_genetic_rules(X, y)
        else:
            # Original enhanced rule generation
            self.rules = []
            
            for class_label in self.classes_:
                class_data = X[y == class_label]
                n_rules_per_class = self.n_rules // len(self.classes_)
                
                for rule_idx in range(n_rules_per_class):
                    # Select features based on importance
                    feature_importance = np.var(class_data, axis=0)
                    selected_features = np.random.choice(
                        self.n_features_, 
                        min(3, self.n_features_), 
                        replace=False,
                        p=feature_importance / feature_importance.sum()
                    )
                    
                    antecedents = []
                    for feature_idx in selected_features:
                        feature_values = class_data[:, feature_idx]
                        
                        best_fuzzy_set = 0
                        best_score = 0
                        
                        for j, fuzzy_set in enumerate(self.fuzzy_sets[feature_idx]):
                            memberships = [fuzzy_set.membership(val) for val in feature_values]
                            score = np.mean(memberships)
                            if score > best_score:
                                best_score = score
                                best_fuzzy_set = j
                        
                        antecedents.append((feature_idx, best_fuzzy_set))
                    
                    support = len(class_data) / len(X)
                    confidence = min(1.0, support * 2)
                    
                    rule = AdvancedFuzzyRule(antecedents, class_label, weight=1.0, confidence=confidence)
                    self.rules.append(rule)
    
    def _forward_pass_advanced(self, X):
        """Advanced forward pass with sophisticated aggregation"""
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        
        # Calculate firing strengths for each rule
        firing_strengths = np.zeros((n_samples, len(self.rules)))
        for i, rule in enumerate(self.rules):
            for j in range(n_samples):
                firing_strengths[j, i] = rule.firing_strength(X[j], self.fuzzy_sets)
        
        # Advanced normalization with temperature scaling
        temperature = 2.0  # Temperature for softmax
        if np.sum(firing_strengths) > 0:
            normalized_strengths = softmax(firing_strengths / temperature, axis=1)
        else:
            normalized_strengths = firing_strengths
        
        # Calculate class outputs with weighted aggregation
        class_outputs = np.zeros((n_samples, n_classes))
        for i, rule in enumerate(self.rules):
            class_idx = np.where(self.classes_ == rule.consequent)[0][0]
            class_outputs[:, class_idx] += normalized_strengths[:, i] * rule.confidence
        
        return class_outputs, firing_strengths
    
    def _backward_pass_advanced(self, X, y, class_outputs, firing_strengths, epoch):
        """Advanced backward pass with sophisticated optimization"""
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        
        # Convert y to one-hot encoding
        y_onehot = np.zeros((n_samples, n_classes))
        for i, class_label in enumerate(y):
            class_idx = np.where(self.classes_ == class_label)[0][0]
            y_onehot[i, class_idx] = 1
        
        # Calculate error
        error = class_outputs - y_onehot
        
        # Advanced learning rate scheduling
        if self.adaptive_learning:
            if epoch < 100:
                current_lr = self.learning_rate
            elif epoch < 300:
                current_lr = self.learning_rate * 0.5
            else:
                current_lr = self.learning_rate * 0.1
        else:
            current_lr = self.learning_rate
        
        # Update rule weights and confidences with momentum
        momentum = 0.9
        if not hasattr(self, 'weight_momentum'):
            self.weight_momentum = {}
            self.confidence_momentum = {}
        
        for i, rule in enumerate(self.rules):
            class_idx = np.where(self.classes_ == rule.consequent)[0][0]
            rule_error = np.mean(error[:, class_idx])
            
            # Update weight with momentum
            if i not in self.weight_momentum:
                self.weight_momentum[i] = 0
            self.weight_momentum[i] = momentum * self.weight_momentum[i] + (1 - momentum) * rule_error
            rule.weight -= current_lr * self.weight_momentum[i]
            rule.weight = max(0.01, min(3.0, rule.weight))
            
            # Update confidence with momentum
            if i not in self.confidence_momentum:
                self.confidence_momentum[i] = 0
            self.confidence_momentum[i] = momentum * self.confidence_momentum[i] + (1 - momentum) * rule_error * 0.1
            rule.confidence -= current_lr * self.confidence_momentum[i]
            rule.confidence = max(0.01, min(1.0, rule.confidence))
    
    def _prune_rules_advanced(self, X, y, threshold=0.05):
        """Advanced rule pruning with multiple criteria"""
        if not self.rule_pruning:
            return
        
        # Calculate rule importance using multiple metrics
        rule_importance = []
        for rule in self.rules:
            importance = 0
            coverage = 0
            accuracy = 0
            
            for i in range(len(X)):
                firing_strength = rule.firing_strength(X[i], self.fuzzy_sets)
                if firing_strength > 0.1:
                    coverage += 1
                    if y[i] == rule.consequent:
                        accuracy += 1
                    importance += firing_strength
            
            if coverage > 0:
                accuracy = accuracy / coverage
                coverage = coverage / len(X)
                # Combined importance: accuracy * coverage * firing strength
                combined_importance = accuracy * coverage * (importance / len(X))
                rule_importance.append(combined_importance)
            else:
                rule_importance.append(0)
        
        # Keep only important rules
        important_rules = []
        for i, rule in enumerate(self.rules):
            if rule_importance[i] > threshold:
                important_rules.append(rule)
        
        self.rules = important_rules
        if self.verbose:
            print(f"Advanced pruning: {len(self.rules)} rules remaining (threshold: {threshold})")
    
    def fit(self, X, y):
        """Advanced training with sophisticated optimization"""
        X = np.array(X)
        y = np.array(y)
        
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        
        if self.verbose:
            print(f"Training Advanced ANFIS with {self.n_rules} rules for {len(self.classes_)} classes")
        
        # Initialize fuzzy sets
        self._initialize_advanced_fuzzy_sets(X)
        
        # Generate rules
        self._generate_enhanced_rules(X, y)
        
        # Training loop with advanced optimization
        best_loss = float('inf')
        patience = 50
        patience_counter = 0
        
        for epoch in range(self.n_epochs):
            # Forward pass
            class_outputs, firing_strengths = self._forward_pass_advanced(X)
            
            # Calculate loss with advanced regularization
            y_onehot = np.zeros((len(y), len(self.classes_)))
            for i, class_label in enumerate(y):
                class_idx = np.where(self.classes_ == class_label)[0][0]
                y_onehot[i, class_idx] = 1
            
            mse_loss = np.mean((class_outputs - y_onehot) ** 2)
            reg_loss = self.regularization * sum(rule.weight ** 2 for rule in self.rules)
            total_loss = mse_loss + reg_loss
            
            # Backward pass
            self._backward_pass_advanced(X, y, class_outputs, firing_strengths, epoch)
            
            # Store training history
            self.training_history.append(total_loss)
            
            # Early stopping with best model saving
            if total_loss < best_loss:
                best_loss = total_loss
                patience_counter = 0
                # Save best weights
                self.best_weights = [(rule.weight, rule.confidence) for rule in self.rules]
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                if self.verbose:
                    print(f"Early stopping at epoch {epoch}")
                break
            
            if self.verbose and epoch % 50 == 0:
                print(f"Epoch {epoch}, Loss: {total_loss:.4f}")
        
        # Restore best weights
        if self.best_weights:
            for i, rule in enumerate(self.rules):
                if i < len(self.best_weights):
                    rule.weight, rule.confidence = self.best_weights[i]
        
        # Advanced pruning
        self._prune_rules_advanced(X, y)
        
        return self
    
    def predict(self, X):
        """Make predictions with confidence"""
        X = np.array(X)
        class_outputs, _ = self._forward_pass_advanced(X)
        predictions = self.classes_[np.argmax(class_outputs, axis=1)]
        return predictions
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        X = np.array(X)
        class_outputs, _ = self._forward_pass_advanced(X)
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
    
    def evaluate_model(self, X_test, y_test, feature_names=None):
        """Enhanced model evaluation with F1 score"""
        y_pred = self.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        print(f"Advanced ANFIS Model Performance:")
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
        plt.title('Advanced ANFIS Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()
        
        return accuracy, f1_macro, f1_weighted

    def plot_training_history(self):
        """Plot loss across epochs for the advanced ANFIS."""
        plt.figure(figsize=(10, 6))
        plt.plot(self.training_history)
        plt.title('Advanced ANFIS Training History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.show()

class HyperparameterOptimizer:
    """Hyperparameter optimization for ANFIS"""
    
    def __init__(self, X_train, y_train, X_val, y_val):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.best_params = None
        self.best_score = 0
    
    def optimize(self):
        """Optimize hyperparameters using grid search"""
        param_grid = {
            'n_rules': [30, 40, 50, 60],
            'learning_rate': [0.001, 0.005, 0.01, 0.02],
            'regularization': [0.0001, 0.001, 0.01],
            'membership_type': ['gaussian', 'bell'],
            'rule_generation': ['genetic', 'enhanced']
        }
        
        best_score = 0
        best_params = None
        
        for n_rules in param_grid['n_rules']:
            for lr in param_grid['learning_rate']:
                for reg in param_grid['regularization']:
                    for mem_type in param_grid['membership_type']:
                        for rule_gen in param_grid['rule_generation']:
                            print(f"Testing: n_rules={n_rules}, lr={lr}, reg={reg}, mem={mem_type}, rule={rule_gen}")
                            
                            model = AdvancedANFISClassifier(
                                n_rules=n_rules,
                                learning_rate=lr,
                                regularization=reg,
                                membership_type=mem_type,
                                rule_generation=rule_gen,
                                n_epochs=100,  # Reduced for speed
                                verbose=False
                            )
                            
                            model.fit(self.X_train, self.y_train)
                            y_pred = model.predict(self.X_val)
                            score = accuracy_score(self.y_val, y_pred)
                            
                            if score > best_score:
                                best_score = score
                                best_params = {
                                    'n_rules': n_rules,
                                    'learning_rate': lr,
                                    'regularization': reg,
                                    'membership_type': mem_type,
                                    'rule_generation': rule_gen
                                }
                                print(f"New best score: {best_score:.4f}")
        
        self.best_params = best_params
        self.best_score = best_score
        print(f"Best parameters: {best_params}")
        print(f"Best validation score: {best_score:.4f}")
        
        return best_params, best_score
    
    def plot_training_history(self):
        """Plot training history"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.training_history)
        plt.title('Advanced ANFIS Training History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.show()

def main():
    """Example usage of advanced ANFIS"""
    print("Advanced ANFIS Model for High Accuracy Alzheimer's Disease Classification")
    print("Target: 0.8890 accuracy")

if __name__ == "__main__":
    main()
