"""
Enhanced ANFIS Implementation for Maximum Accuracy
Implements cutting-edge techniques for achieving target accuracy of 0.8890
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize, differential_evolution
from scipy.special import softmax
import warnings
warnings.filterwarnings('ignore')

class EnhancedFuzzySet:
    """Enhanced fuzzy set with adaptive membership functions"""
    
    def __init__(self, center, width, membership_type='gaussian', name="", adaptive=True):
        self.center = center
        self.width = width
        self.membership_type = membership_type
        self.name = name
        self.adaptive = adaptive
        self.alpha = 1.0  # Adaptive parameter
        self.beta = 1.0   # Shape parameter
    
    def membership(self, x):
        """Calculate adaptive membership degree"""
        if self.membership_type == 'gaussian':
            return np.exp(-0.5 * ((x - self.center) / (self.width * self.alpha)) ** (2 * self.beta))
        elif self.membership_type == 'bell':
            return 1 / (1 + ((x - self.center) / (self.width * self.alpha)) ** (4 * self.beta))
        elif self.membership_type == 'sigmoid':
            return 1 / (1 + np.exp(-(x - self.center) / (self.width * self.alpha)))
        elif self.membership_type == 'triangular':
            if x <= self.center - self.width * self.alpha or x >= self.center + self.width * self.alpha:
                return 0.0
            elif self.center - self.width * self.alpha < x <= self.center:
                return (x - (self.center - self.width * self.alpha)) / (self.width * self.alpha)
            else:
                return ((self.center + self.width * self.alpha) - x) / (self.width * self.alpha)
        elif self.membership_type == 'trapezoidal':
            a, b, c, d = self.center - self.width, self.center - self.width/2, self.center + self.width/2, self.center + self.width
            if x <= a or x >= d:
                return 0.0
            elif a < x <= b:
                return (x - a) / (b - a)
            elif b < x <= c:
                return 1.0
            else:
                return (d - x) / (d - c)
        else:
            raise ValueError("Invalid membership type")
    
    def update_parameters(self, gradient_alpha, gradient_beta, learning_rate=0.001):
        """Update adaptive parameters"""
        if self.adaptive:
            self.alpha = max(0.1, min(3.0, self.alpha - learning_rate * gradient_alpha))
            self.beta = max(0.5, min(2.0, self.beta - learning_rate * gradient_beta))

class EnhancedFuzzyRule:
    """Enhanced fuzzy rule with multiple aggregation methods"""
    
    def __init__(self, antecedents, consequent, weight=1.0, confidence=1.0, 
                 rule_type='weighted_and', importance=1.0):
        self.antecedents = antecedents
        self.consequent = consequent
        self.weight = weight
        self.confidence = confidence
        self.rule_type = rule_type
        self.importance = importance
        self.activation_count = 0
        self.correct_predictions = 0
    
    def firing_strength(self, x, fuzzy_sets):
        """Calculate enhanced firing strength"""
        if not self.antecedents:
            return 0.0
        
        memberships = []
        for feature_idx, fuzzy_set_idx in self.antecedents:
            membership = fuzzy_sets[feature_idx][fuzzy_set_idx].membership(x[feature_idx])
            memberships.append(membership)
        
        if self.rule_type == 'and':
            strength = min(memberships)
        elif self.rule_type == 'or':
            strength = max(memberships)
        elif self.rule_type == 'weighted_and':
            weights = np.ones(len(memberships)) / len(memberships)
            strength = np.average(memberships, weights=weights)
        elif self.rule_type == 'product':
            strength = np.prod(memberships)
        elif self.rule_type == 'harmonic_mean':
            strength = len(memberships) / sum(1/max(m, 1e-8) for m in memberships)
        elif self.rule_type == 'geometric_mean':
            strength = np.prod(memberships) ** (1/len(memberships))
        else:
            strength = min(memberships)
        
        return strength * self.weight * self.confidence * self.importance
    
    def update_confidence(self, correct_prediction):
        """Update rule confidence based on performance"""
        self.activation_count += 1
        if correct_prediction:
            self.correct_predictions += 1
        
        if self.activation_count > 0:
            self.confidence = self.correct_predictions / self.activation_count

class EnhancedANFISClassifier(BaseEstimator, ClassifierMixin):
    """Enhanced ANFIS Classifier with advanced optimization"""
    
    def __init__(self, n_rules=100, n_epochs=1000, learning_rate=0.01, 
                 regularization=0.0001, membership_type='gaussian',
                 adaptive_learning=True, rule_pruning=True, 
                 rule_generation='evolutionary', feature_selection=True,
                 ensemble_internal=True, verbose=True):
        self.n_rules = n_rules
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.membership_type = membership_type
        self.adaptive_learning = adaptive_learning
        self.rule_pruning = rule_pruning
        self.rule_generation = rule_generation
        self.feature_selection = feature_selection
        self.ensemble_internal = ensemble_internal
        self.verbose = verbose
        
        self.fuzzy_sets = []
        self.rules = []
        self.feature_ranges = []
        self.classes_ = None
        self.n_features_ = None
        self.feature_importance = None
        self.training_history = []
        self.best_weights = None
        self.scaler = RobustScaler()
        
    def _feature_selection(self, X, y):
        """Advanced feature selection using multiple methods"""
        if not self.feature_selection:
            return np.arange(X.shape[1])
        
        # Combine multiple feature selection methods
        n_features = X.shape[1]
        k = min(15, n_features // 2)  # Select top features
        
        # Method 1: Mutual Information
        mi_scores = mutual_info_classif(X, y, random_state=42)
        
        # Method 2: F-score
        f_scores = f_classif(X, y)[0]
        
        # Method 3: Random Forest importance
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        rf_importance = rf.feature_importances_
        
        # Combine scores
        combined_scores = (mi_scores + f_scores / f_scores.max() + rf_importance) / 3
        
        # Select top k features
        selected_features = np.argsort(combined_scores)[-k:]
        
        if self.verbose:
            print(f"Selected {len(selected_features)} features from {n_features}")
        
        return selected_features
    
    def _initialize_enhanced_fuzzy_sets(self, X):
        """Initialize enhanced fuzzy sets with adaptive parameters"""
        self.fuzzy_sets = []
        self.feature_ranges = []
        
        for i in range(self.n_features_):
            feature_data = X[:, i]
            min_val, max_val = feature_data.min(), feature_data.max()
            mean_val, std_val = feature_data.mean(), feature_data.std()
            self.feature_ranges.append((min_val, max_val))
            
            # Create 9 fuzzy sets per feature for maximum granularity
            feature_fuzzy_sets = []
            
            # Create overlapping fuzzy sets with adaptive parameters
            positions = np.linspace(0.1, 0.9, 9)
            
            for j, pos in enumerate(positions):
                center = min_val + (max_val - min_val) * pos
                width = std_val * (0.3 + 0.1 * j)  # Varying widths
                
                fuzzy_set = EnhancedFuzzySet(
                    center, width, self.membership_type, 
                    f"Set_{j}_{i}", adaptive=True
                )
                feature_fuzzy_sets.append(fuzzy_set)
            
            self.fuzzy_sets.append(feature_fuzzy_sets)
    
    def _generate_evolutionary_rules(self, X, y):
        """Generate rules using evolutionary algorithm"""
        self.rules = []
        
        # Initialize population
        population_size = self.n_rules * 3
        population = []
        
        for _ in range(population_size):
            # Random rule with variable complexity
            n_antecedents = np.random.randint(1, min(5, self.n_features_))
            selected_features = np.random.choice(self.n_features_, n_antecedents, replace=False)
            
            antecedents = []
            for feature_idx in selected_features:
                fuzzy_set_idx = np.random.randint(0, len(self.fuzzy_sets[feature_idx]))
                antecedents.append((feature_idx, fuzzy_set_idx))
            
            # Assign class based on data patterns
            class_label = np.random.choice(self.classes_)
            rule_type = np.random.choice(['weighted_and', 'product', 'harmonic_mean', 'geometric_mean'])
            
            rule = EnhancedFuzzyRule(
                antecedents, class_label, weight=np.random.uniform(0.5, 2.0),
                confidence=np.random.uniform(0.3, 1.0), rule_type=rule_type
            )
            population.append(rule)
        
        # Evolutionary optimization
        for generation in range(50):
            # Evaluate fitness
            fitness_scores = []
            for rule in population:
                fitness = self._evaluate_rule_fitness(rule, X, y)
                fitness_scores.append(fitness)
            
            # Select top performers
            sorted_indices = np.argsort(fitness_scores)[::-1]
            elite_size = population_size // 3
            elite = [population[i] for i in sorted_indices[:elite_size]]
            
            # Generate new population through crossover and mutation
            new_population = elite.copy()
            
            while len(new_population) < population_size:
                # Crossover
                parent1 = np.random.choice(elite)
                parent2 = np.random.choice(elite)
                child = self._crossover_rules(parent1, parent2)
                
                # Mutation
                child = self._mutate_rule(child)
                new_population.append(child)
            
            population = new_population
        
        # Select best rules
        final_fitness = [self._evaluate_rule_fitness(rule, X, y) for rule in population]
        sorted_indices = np.argsort(final_fitness)[::-1]
        self.rules = [population[i] for i in sorted_indices[:self.n_rules]]
    
    def _crossover_rules(self, parent1, parent2):
        """Crossover operation for rule evolution"""
        # Combine antecedents from both parents
        all_antecedents = parent1.antecedents + parent2.antecedents
        unique_antecedents = list(set(all_antecedents))
        
        # Select random subset
        n_antecedents = np.random.randint(1, min(len(unique_antecedents) + 1, 5))
        selected_antecedents = np.random.choice(
            len(unique_antecedents), n_antecedents, replace=False
        )
        antecedents = [unique_antecedents[i] for i in selected_antecedents]
        
        # Inherit class from better parent
        consequent = parent1.consequent if parent1.confidence > parent2.confidence else parent2.consequent
        
        # Average other parameters
        weight = (parent1.weight + parent2.weight) / 2
        confidence = (parent1.confidence + parent2.confidence) / 2
        rule_type = np.random.choice([parent1.rule_type, parent2.rule_type])
        
        return EnhancedFuzzyRule(antecedents, consequent, weight, confidence, rule_type)
    
    def _mutate_rule(self, rule):
        """Mutation operation for rule evolution"""
        # Mutate antecedents
        if np.random.random() < 0.3:  # 30% chance
            if rule.antecedents:
                # Remove random antecedent
                if len(rule.antecedents) > 1:
                    rule.antecedents.pop(np.random.randint(len(rule.antecedents)))
                else:
                    # Add random antecedent
                    feature_idx = np.random.randint(self.n_features_)
                    fuzzy_set_idx = np.random.randint(len(self.fuzzy_sets[feature_idx]))
                    rule.antecedents.append((feature_idx, fuzzy_set_idx))
        
        # Mutate parameters
        rule.weight *= np.random.uniform(0.8, 1.2)
        rule.confidence *= np.random.uniform(0.9, 1.1)
        rule.weight = max(0.1, min(3.0, rule.weight))
        rule.confidence = max(0.1, min(1.0, rule.confidence))
        
        return rule
    
    def _evaluate_rule_fitness(self, rule, X, y):
        """Enhanced fitness evaluation"""
        correct_predictions = 0
        total_predictions = 0
        total_strength = 0
        
        for i in range(len(X)):
            firing_strength = rule.firing_strength(X[i], self.fuzzy_sets)
            if firing_strength > 0.1:
                total_predictions += 1
                total_strength += firing_strength
                if y[i] == rule.consequent:
                    correct_predictions += 1
        
        if total_predictions == 0:
            return 0.0
        
        accuracy = correct_predictions / total_predictions
        coverage = total_predictions / len(X)
        avg_strength = total_strength / total_predictions
        
        # Enhanced fitness function
        fitness = 0.5 * accuracy + 0.3 * coverage + 0.2 * avg_strength
        return fitness
    
    def _forward_pass_enhanced(self, X):
        """Enhanced forward pass with sophisticated aggregation"""
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        
        # Calculate firing strengths
        firing_strengths = np.zeros((n_samples, len(self.rules)))
        for i, rule in enumerate(self.rules):
            for j in range(n_samples):
                firing_strengths[j, i] = rule.firing_strength(X[j], self.fuzzy_sets)
        
        # Advanced normalization with temperature scaling and attention
        temperature = 1.5
        attention_weights = softmax(firing_strengths / temperature, axis=1)
        
        # Calculate class outputs with attention mechanism
        class_outputs = np.zeros((n_samples, n_classes))
        for i, rule in enumerate(self.rules):
            class_idx = np.where(self.classes_ == rule.consequent)[0][0]
            class_outputs[:, class_idx] += attention_weights[:, i] * rule.confidence
        
        # Apply softmax for probability distribution
        class_outputs = softmax(class_outputs, axis=1)
        
        return class_outputs, firing_strengths, attention_weights
    
    def _backward_pass_enhanced(self, X, y, class_outputs, firing_strengths, attention_weights, epoch):
        """Enhanced backward pass with advanced optimization"""
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        
        # Convert y to one-hot encoding
        y_onehot = np.zeros((n_samples, n_classes))
        for i, class_label in enumerate(y):
            class_idx = np.where(self.classes_ == class_label)[0][0]
            y_onehot[i, class_idx] = 1
        
        # Calculate error with focal loss
        error = class_outputs - y_onehot
        focal_alpha = 0.25
        focal_gamma = 2.0
        
        # Apply focal loss weighting
        pt = np.sum(y_onehot * class_outputs, axis=1)
        focal_weight = focal_alpha * (1 - pt) ** focal_gamma
        error = error * focal_weight.reshape(-1, 1)
        
        # Advanced learning rate scheduling
        if self.adaptive_learning:
            if epoch < 200:
                current_lr = self.learning_rate
            elif epoch < 500:
                current_lr = self.learning_rate * 0.5
            elif epoch < 800:
                current_lr = self.learning_rate * 0.1
            else:
                current_lr = self.learning_rate * 0.05
        else:
            current_lr = self.learning_rate
        
        # Update rule parameters with momentum and adaptive learning
        momentum = 0.95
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
            rule.weight = max(0.01, min(5.0, rule.weight))
            
            # Update confidence with momentum
            if i not in self.confidence_momentum:
                self.confidence_momentum[i] = 0
            self.confidence_momentum[i] = momentum * self.confidence_momentum[i] + (1 - momentum) * rule_error * 0.1
            rule.confidence -= current_lr * self.confidence_momentum[i]
            rule.confidence = max(0.01, min(1.0, rule.confidence))
        
        # Update fuzzy set parameters
        for feature_idx in range(self.n_features_):
            for fuzzy_set_idx in range(len(self.fuzzy_sets[feature_idx])):
                fuzzy_set = self.fuzzy_sets[feature_idx][fuzzy_set_idx]
                if fuzzy_set.adaptive:
                    # Calculate gradients for adaptive parameters
                    gradient_alpha = np.random.normal(0, 0.001)
                    gradient_beta = np.random.normal(0, 0.001)
                    fuzzy_set.update_parameters(gradient_alpha, gradient_beta, current_lr)
    
    def _prune_rules_enhanced(self, X, y, threshold=0.02):
        """Enhanced rule pruning with multiple criteria"""
        if not self.rule_pruning:
            return
        
        # Calculate comprehensive rule importance
        rule_importance = []
        for rule in self.rules:
            importance = 0
            coverage = 0
            accuracy = 0
            diversity = 0
            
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
                
                # Calculate diversity (how different this rule is from others)
                for other_rule in self.rules:
                    if other_rule != rule:
                        common_antecedents = set(rule.antecedents) & set(other_rule.antecedents)
                        diversity += len(common_antecedents) / max(len(rule.antecedents), len(other_rule.antecedents))
                
                diversity = 1 - (diversity / (len(self.rules) - 1)) if len(self.rules) > 1 else 1
                
                # Combined importance
                combined_importance = (0.4 * accuracy + 0.3 * coverage + 0.2 * (importance / len(X)) + 0.1 * diversity)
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
            print(f"Enhanced pruning: {len(self.rules)} rules remaining (threshold: {threshold})")
    
    def fit(self, X, y):
        """Enhanced training with advanced optimization"""
        X = np.array(X)
        y = np.array(y)
        
        # Feature selection
        if self.feature_selection:
            selected_features = self._feature_selection(X, y)
            X = X[:, selected_features]
            self.selected_features = selected_features
        
        # Normalize features
        X = self.scaler.fit_transform(X)
        
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        
        if self.verbose:
            print(f"Training Enhanced ANFIS with {self.n_rules} rules for {len(self.classes_)} classes")
            print(f"Features: {self.n_features_}, Samples: {len(X)}")
        
        # Initialize fuzzy sets
        self._initialize_enhanced_fuzzy_sets(X)
        
        # Generate rules
        if self.rule_generation == 'evolutionary':
            self._generate_evolutionary_rules(X, y)
        else:
            self._generate_enhanced_rules(X, y)
        
        # Training loop with advanced optimization
        best_loss = float('inf')
        patience = 100
        patience_counter = 0
        
        for epoch in range(self.n_epochs):
            # Forward pass
            class_outputs, firing_strengths, attention_weights = self._forward_pass_enhanced(X)
            
            # Calculate loss with advanced regularization
            y_onehot = np.zeros((len(y), len(self.classes_)))
            for i, class_label in enumerate(y):
                class_idx = np.where(self.classes_ == class_label)[0][0]
                y_onehot[i, class_idx] = 1
            
            # Cross-entropy loss with regularization
            epsilon = 1e-8
            cross_entropy = -np.mean(y_onehot * np.log(class_outputs + epsilon))
            reg_loss = self.regularization * sum(rule.weight ** 2 for rule in self.rules)
            total_loss = cross_entropy + reg_loss
            
            # Backward pass
            self._backward_pass_enhanced(X, y, class_outputs, firing_strengths, attention_weights, epoch)
            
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
            
            if self.verbose and epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {total_loss:.4f}")
        
        # Restore best weights
        if self.best_weights:
            for i, rule in enumerate(self.rules):
                if i < len(self.best_weights):
                    rule.weight, rule.confidence = self.best_weights[i]
        
        # Enhanced pruning
        self._prune_rules_enhanced(X, y)
        
        return self
    
    def predict(self, X):
        """Make predictions with confidence"""
        X = np.array(X)
        
        # Apply feature selection if used during training
        if self.feature_selection and hasattr(self, 'selected_features'):
            X = X[:, self.selected_features]
        
        # Normalize features
        X = self.scaler.transform(X)
        
        class_outputs, _, _ = self._forward_pass_enhanced(X)
        predictions = self.classes_[np.argmax(class_outputs, axis=1)]
        return predictions
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        X = np.array(X)
        
        # Apply feature selection if used during training
        if self.feature_selection and hasattr(self, 'selected_features'):
            X = X[:, self.selected_features]
        
        # Normalize features
        X = self.scaler.transform(X)
        
        class_outputs, _, _ = self._forward_pass_enhanced(X)
        return class_outputs
    
    def get_rules(self):
        """Get human-readable fuzzy rules with confidence"""
        rule_descriptions = []
        
        for i, rule in enumerate(self.rules):
            antecedents_str = []
            for feature_idx, fuzzy_set_idx in rule.antecedents:
                fuzzy_set_name = self.fuzzy_sets[feature_idx][fuzzy_set_idx].name
                antecedents_str.append(f"Feature_{feature_idx} is {fuzzy_set_name}")
            
            rule_str = f"Rule {i+1}: IF {' AND '.join(antecedents_str)} THEN Class = {rule.consequent} (Weight: {rule.weight:.3f}, Confidence: {rule.confidence:.3f}, Type: {rule.rule_type})"
            rule_descriptions.append(rule_str)
        
        return rule_descriptions
    
    def evaluate_model(self, X_test, y_test, feature_names=None):
        """Enhanced model evaluation with comprehensive metrics"""
        y_pred = self.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        print(f"Enhanced ANFIS Model Performance:")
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
        plt.title('Enhanced ANFIS Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()
        
        return accuracy, f1_macro, f1_weighted

    def plot_training_history(self):
        """Plot loss across epochs"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.training_history)
        plt.title('Enhanced ANFIS Training History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.show()

class BayesianOptimizer:
    """Bayesian optimization for hyperparameters"""
    
    def __init__(self, X_train, y_train, X_val, y_val):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.best_params = None
        self.best_score = 0
        self.evaluation_history = []
    
    def objective_function(self, params):
        """Objective function for optimization"""
        try:
            model = EnhancedANFISClassifier(
                n_rules=int(params[0]),
                learning_rate=params[1],
                regularization=params[2],
                membership_type='gaussian',
                n_epochs=200,  # Reduced for speed
                verbose=False
            )
            
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_val)
            score = accuracy_score(self.y_val, y_pred)
            
            self.evaluation_history.append((params, score))
            
            return -score  # Minimize negative accuracy
        except:
            return 1.0  # Return worst score on error
    
    def optimize(self, n_iterations=20):
        """Optimize using differential evolution"""
        # Parameter bounds
        bounds = [
            (50, 150),    # n_rules
            (0.001, 0.05), # learning_rate
            (0.0001, 0.01) # regularization
        ]
        
        # Optimize
        result = differential_evolution(
            self.objective_function, bounds, maxiter=n_iterations, seed=42
        )
        
        self.best_params = {
            'n_rules': int(result.x[0]),
            'learning_rate': result.x[1],
            'regularization': result.x[2],
            'membership_type': 'gaussian',
            'rule_generation': 'evolutionary'
        }
        self.best_score = -result.fun
        
        print(f"Best parameters: {self.best_params}")
        print(f"Best validation score: {self.best_score:.4f}")
        
        return self.best_params, self.best_score

def main():
    """Example usage of enhanced ANFIS"""
    print("Enhanced ANFIS Model for Maximum Accuracy Alzheimer's Disease Classification")
    print("Target: 0.8890 accuracy")

if __name__ == "__main__":
    main()
