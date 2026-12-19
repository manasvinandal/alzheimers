"""
Enhanced Preprocessor with Advanced Feature Engineering
Implements cutting-edge techniques for maximum feature quality
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer, PowerTransformer
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.decomposition import PCA, FastICA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN, SVMSMOTE
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import ElasticNet, Lasso, Ridge
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class EnhancedFeatureEngineer:
    """Advanced feature engineering for maximum information extraction"""
    
    def __init__(self):
        self.feature_transformations = {}
        self.cluster_models = {}
        self.pca_model = None
        self.ica_model = None
        
    def create_clinical_ratios(self, df):
        """Create clinically meaningful ratio features"""
        ratios = {}
        
        # Brain volume ratios
        if 'etiv' in df.columns and 'nwbv' in df.columns:
            ratios['brain_volume_ratio'] = np.where(
                (df['etiv'] > 0) & df['etiv'].notna() & df['nwbv'].notna(),
                df['nwbv'] / df['etiv'],
                np.nan
            )
        
        # Age-adjusted features
        if 'age' in df.columns:
            if 'mmse' in df.columns:
                ratios['mmse_age_ratio'] = np.where(
                    (df['age'] > 0) & df['age'].notna() & df['mmse'].notna(),
                    df['mmse'] / df['age'],
                    np.nan
                )
            if 'education' in df.columns:
                ratios['education_age_ratio'] = np.where(
                    (df['age'] > 0) & df['age'].notna() & df['education'].notna(),
                    df['education'] / df['age'],
                    np.nan
                )
        
        # Cognitive performance ratios
        if 'mmse' in df.columns and 'cdr' in df.columns:
            ratios['cognitive_performance'] = np.where(
                (df['cdr'] > 0) & df['cdr'].notna() & df['mmse'].notna(),
                df['mmse'] / df['cdr'],
                np.nan
            )
        
        # Socioeconomic ratios
        if 'education' in df.columns and 'ses' in df.columns:
            ratios['socioeconomic_index'] = df['education'] * df['ses']
        
        return pd.DataFrame(ratios)
    
    def create_interaction_features(self, df):
        """Create interaction features between important variables"""
        interactions = {}
        
        # Age interactions
        if 'age' in df.columns:
            for col in ['mmse', 'education', 'cdr', 'ses']:
                if col in df.columns:
                    interactions[f'age_{col}_interaction'] = df['age'] * df[col]
        
        # MMSE interactions
        if 'mmse' in df.columns:
            for col in ['education', 'cdr', 'nwbv']:
                if col in df.columns:
                    interactions[f'mmse_{col}_interaction'] = df['mmse'] * df[col]
        
        # Education interactions
        if 'education' in df.columns:
            for col in ['cdr', 'ses', 'nwbv']:
                if col in df.columns:
                    interactions[f'education_{col}_interaction'] = df['education'] * df[col]
        
        return pd.DataFrame(interactions)
    
    def create_polynomial_features(self, df, degree=2):
        """Create polynomial features for non-linear relationships"""
        polynomial_features = {}
        
        # Key features for polynomial expansion
        key_features = ['age', 'mmse', 'education', 'cdr', 'nwbv', 'etiv']
        
        for feature in key_features:
            if feature in df.columns:
                for d in range(2, degree + 1):
                    polynomial_features[f'{feature}_power_{d}'] = df[feature] ** d
        
        return pd.DataFrame(polynomial_features)
    
    def create_statistical_features(self, df):
        """Create statistical features for each sample"""
        statistical_features = {}
        
        # Calculate rolling statistics for temporal-like data
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col != 'diagnosis':  # Skip target variable
                # Only process if column has valid data
                if df[col].notna().sum() > 0:
                    col_std = df[col].std()
                    if col_std > 0:  # Avoid division by zero
                        # Z-score for each sample
                        statistical_features[f'{col}_zscore'] = (df[col] - df[col].mean()) / col_std
                    else:
                        statistical_features[f'{col}_zscore'] = 0
                    
                    # Percentile rank
                    statistical_features[f'{col}_percentile'] = df[col].rank(pct=True)
                    
                    # Deviation from median
                    statistical_features[f'{col}_median_deviation'] = df[col] - df[col].median()
        
        return pd.DataFrame(statistical_features)
    
    def create_cluster_features(self, df, n_clusters=5):
        """Create cluster-based features"""
        cluster_features = {}
        
        # Prepare data for clustering
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if 'diagnosis' in numeric_cols:
            numeric_cols = numeric_cols.drop('diagnosis')
        
        if len(numeric_cols) > 1:
            X_cluster = df[numeric_cols].fillna(df[numeric_cols].median())
            
            # K-means clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            cluster_labels = kmeans.fit_predict(X_cluster)
            
            cluster_features['cluster_label'] = cluster_labels
            
            # Distance to cluster centers
            for i in range(n_clusters):
                cluster_center = kmeans.cluster_centers_[i]
                distances = np.linalg.norm(X_cluster - cluster_center, axis=1)
                cluster_features[f'distance_to_cluster_{i}'] = distances
            
            self.cluster_models['kmeans'] = kmeans
        
        return pd.DataFrame(cluster_features)
    
    def create_dimensionality_reduction_features(self, df, n_components=5):
        """Create features using dimensionality reduction"""
        dr_features = {}
        
        # Prepare data
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if 'diagnosis' in numeric_cols:
            numeric_cols = numeric_cols.drop('diagnosis')
        
        if len(numeric_cols) > n_components:
            X_dr = df[numeric_cols].fillna(df[numeric_cols].median())
            
            # PCA features
            pca = PCA(n_components=n_components, random_state=42)
            pca_features = pca.fit_transform(X_dr)
            
            for i in range(n_components):
                dr_features[f'pca_component_{i}'] = pca_features[:, i]
            
            self.pca_model = pca
            
            # ICA features
            ica = FastICA(n_components=n_components, random_state=42)
            ica_features = ica.fit_transform(X_dr)
            
            for i in range(n_components):
                dr_features[f'ica_component_{i}'] = ica_features[:, i]
            
            self.ica_model = ica
        
        return pd.DataFrame(dr_features)
    
    def create_advanced_features(self, df):
        """Create all advanced features"""
        print("Creating advanced features...")
        
        all_features = []
        
        # Clinical ratios
        ratios = self.create_clinical_ratios(df)
        if not ratios.empty:
            all_features.append(ratios)
            print(f"Created {len(ratios.columns)} clinical ratio features")
        
        # Interaction features
        interactions = self.create_interaction_features(df)
        if not interactions.empty:
            all_features.append(interactions)
            print(f"Created {len(interactions.columns)} interaction features")
        
        # Polynomial features
        polynomials = self.create_polynomial_features(df, degree=2)
        if not polynomials.empty:
            all_features.append(polynomials)
            print(f"Created {len(polynomials.columns)} polynomial features")
        
        # Statistical features
        statistical = self.create_statistical_features(df)
        if not statistical.empty:
            all_features.append(statistical)
            print(f"Created {len(statistical.columns)} statistical features")
        
        # Cluster features
        clusters = self.create_cluster_features(df)
        if not clusters.empty:
            all_features.append(clusters)
            print(f"Created {len(clusters.columns)} cluster features")
        
        # Dimensionality reduction features
        dr_features = self.create_dimensionality_reduction_features(df)
        if not dr_features.empty:
            all_features.append(dr_features)
            print(f"Created {len(dr_features.columns)} dimensionality reduction features")
        
        # Combine all features
        if all_features:
            combined_features = pd.concat(all_features, axis=1)
            print(f"Total advanced features created: {len(combined_features.columns)}")
            return combined_features
        else:
            print("No advanced features could be created")
            return pd.DataFrame()

class EnhancedFeatureSelector:
    """Advanced feature selection using multiple methods"""
    
    def __init__(self):
        self.selected_features = None
        self.feature_scores = {}
        
    def mutual_information_selection(self, X, y, k=20):
        """Select features using mutual information"""
        mi_scores = mutual_info_classif(X, y, random_state=42)
        selected_indices = np.argsort(mi_scores)[-k:]
        return selected_indices, mi_scores
    
    def f_score_selection(self, X, y, k=20):
        """Select features using F-score"""
        f_scores, _ = f_classif(X, y)
        selected_indices = np.argsort(f_scores)[-k:]
        return selected_indices, f_scores
    
    def random_forest_selection(self, X, y, k=20):
        """Select features using Random Forest importance"""
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        importances = rf.feature_importances_
        selected_indices = np.argsort(importances)[-k:]
        return selected_indices, importances
    
    def elastic_net_selection(self, X, y, alpha=0.01):
        """Select features using Elastic Net regularization"""
        enet = ElasticNet(alpha=alpha, random_state=42, max_iter=1000)
        enet.fit(X, y)
        selected_indices = np.where(np.abs(enet.coef_) > 1e-6)[0]
        return selected_indices, np.abs(enet.coef_)
    
    def recursive_feature_elimination(self, X, y, k=20):
        """Select features using Recursive Feature Elimination"""
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rfe = RFE(rf, n_features_to_select=k)
        rfe.fit(X, y)
        selected_indices = np.where(rfe.support_)[0]
        return selected_indices, rfe.ranking_
    
    def ensemble_feature_selection(self, X, y, k=25):
        """Combine multiple feature selection methods"""
        print(f"Performing ensemble feature selection (target: {k} features)")
        
        # Get feature scores from different methods
        methods = {
            'mutual_info': self.mutual_information_selection(X, y, k),
            'f_score': self.f_score_selection(X, y, k),
            'random_forest': self.random_forest_selection(X, y, k),
            'elastic_net': self.elastic_net_selection(X, y),
            'rfe': self.recursive_feature_elimination(X, y, k)
        }
        
        # Combine scores
        n_features = X.shape[1]
        combined_scores = np.zeros(n_features)
        
        for method_name, (selected_indices, scores) in methods.items():
            if len(scores) == n_features:
                # Normalize scores
                if scores.max() > 0:
                    normalized_scores = scores / scores.max()
                    combined_scores += normalized_scores
                    self.feature_scores[method_name] = normalized_scores
        
        # Select top k features
        selected_indices = np.argsort(combined_scores)[-k:]
        
        print(f"Selected {len(selected_indices)} features using ensemble method")
        
        return selected_indices, combined_scores
    
    def select_features(self, X, y, method='ensemble', k=25):
        """Select features using specified method"""
        if method == 'ensemble':
            return self.ensemble_feature_selection(X, y, k)
        elif method == 'mutual_info':
            return self.mutual_information_selection(X, y, k)
        elif method == 'f_score':
            return self.f_score_selection(X, y, k)
        elif method == 'random_forest':
            return self.random_forest_selection(X, y, k)
        elif method == 'elastic_net':
            return self.elastic_net_selection(X, y)
        elif method == 'rfe':
            return self.recursive_feature_elimination(X, y, k)
        else:
            return self.ensemble_feature_selection(X, y, k)

class EnhancedDataPreprocessor:
    """Enhanced data preprocessor with advanced techniques"""
    
    def __init__(self):
        self.scaler = None
        self.imputer = None
        self.sampler = None
        self.feature_engineer = EnhancedFeatureEngineer()
        self.feature_selector = EnhancedFeatureSelector()
        self.column_mapping = {}
        
    def standardize_column_names(self, df):
        """Standardize column names across datasets"""
        column_mapping = {
            'MMSE': 'mmse',
            'CDR': 'cdr', 
            'Age': 'age',
            'Education': 'education',
            'EDUC': 'education',
            'SES': 'ses',
            'Gender': 'gender',
            'M/F': 'gender',
            'Sex': 'gender',
            'eTIV': 'etiv',
            'nWBV': 'nwbv',
            'Group': 'diagnosis',
            'Dementia': 'diagnosis',
            'Class': 'diagnosis',
            'ASF': 'asf',
            'Handedness': 'handedness'
        }
        
        df_standardized = df.copy()
        for old_name, new_name in column_mapping.items():
            if old_name in df_standardized.columns:
                df_standardized = df_standardized.rename(columns={old_name: new_name})
                self.column_mapping[old_name] = new_name
        
        return df_standardized
    
    def create_diagnosis_groups(self, df):
        """Create standardized diagnosis groups"""
        diagnosis_mapping = {
            'CN': 'Normal',
            'Normal': 'Normal',
            'Nondemented': 'Normal',
            'MCI': 'MCI',
            'AD': 'AD',
            'Demented': 'AD',
            'Dementia': 'AD'
        }
        
        df_grouped = df.copy()
        if 'diagnosis' in df_grouped.columns:
            df_grouped['diagnosis'] = df_grouped['diagnosis'].map(diagnosis_mapping).fillna(df_grouped['diagnosis'])
        
        print(f"Diagnosis distribution after grouping:")
        print(df_grouped['diagnosis'].value_counts())
        
        return df_grouped
    
    def advanced_missing_value_handling(self, df, strategy='iterative_enhanced'):
        """Advanced missing value imputation"""
        print(f"Handling missing values using {strategy} strategy...")
        
        df_imputed = df.copy()
        
        # First, handle infinite values and replace with NaN
        df_imputed = df_imputed.replace([np.inf, -np.inf], np.nan)
        
        if strategy == 'iterative_enhanced':
            # Use iterative imputation with enhanced settings
            numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                # Check if there are any missing values
                if df_imputed[numeric_cols].isnull().any().any():
                    imputer = IterativeImputer(
                        random_state=42,
                        max_iter=20,
                        imputation_order='ascending'
                    )
                    df_imputed[numeric_cols] = imputer.fit_transform(df_imputed[numeric_cols])
                    self.imputer = imputer
                else:
                    print("No missing values found, skipping imputation")
        
        elif strategy == 'knn_enhanced':
            # Use KNN imputation with optimal k
            numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                # Check if there are any missing values
                if df_imputed[numeric_cols].isnull().any().any():
                    imputer = KNNImputer(n_neighbors=5)
                    df_imputed[numeric_cols] = imputer.fit_transform(df_imputed[numeric_cols])
                    self.imputer = imputer
                else:
                    print("No missing values found, skipping imputation")
        
        print("Missing value imputation completed")
        return df_imputed
    
    def advanced_normalization(self, X, method='robust'):
        """Advanced normalization with multiple options"""
        print(f"Applying {method} normalization...")
        
        if method == 'robust':
            scaler = RobustScaler()
        elif method == 'quantile':
            scaler = QuantileTransformer(output_distribution='normal', random_state=42)
        elif method == 'power':
            scaler = PowerTransformer(method='yeo-johnson', standardize=True)
        elif method == 'standard':
            scaler = StandardScaler()
        else:
            scaler = RobustScaler()
        
        X_normalized = scaler.fit_transform(X)
        self.scaler = scaler
        
        print("Normalization completed")
        return X_normalized
    
    def advanced_class_balancing(self, X, y, method='borderline_smote'):
        """Advanced class balancing with multiple methods"""
        print(f"Applying {method} class balancing...")
        
        if method == 'borderline_smote':
            sampler = BorderlineSMOTE(random_state=42, k_neighbors=5)
        elif method == 'adasyn':
            sampler = ADASYN(random_state=42, n_neighbors=5)
        elif method == 'svm_smote':
            sampler = SVMSMOTE(random_state=42, k_neighbors=5)
        elif method == 'smote_enn':
            sampler = SMOTEENN(random_state=42)
        elif method == 'smote_tomek':
            sampler = SMOTETomek(random_state=42)
        elif method == 'smote':
            sampler = SMOTE(random_state=42)
        else:
            sampler = BorderlineSMOTE(random_state=42)
        
        X_balanced, y_balanced = sampler.fit_resample(X, y)
        self.sampler = sampler
        
        print(f"Class balancing completed: {X.shape[0]} -> {X_balanced.shape[0]} samples")
        return X_balanced, y_balanced
    
    def encode_categorical_variables(self, df):
        """Encode categorical variables"""
        df_encoded = df.copy()
        
        # Handle gender encoding
        if 'gender' in df_encoded.columns:
            gender_mapping = {'M': 1, 'Male': 1, 'F': 0, 'Female': 0}
            df_encoded['gender'] = df_encoded['gender'].map(gender_mapping).fillna(df_encoded['gender'])
        
        # Handle handedness encoding
        if 'handedness' in df_encoded.columns:
            handedness_mapping = {'R': 1, 'Right': 1, 'L': 0, 'Left': 0}
            df_encoded['handedness'] = df_encoded['handedness'].map(handedness_mapping).fillna(df_encoded['handedness'])
        
        print("Categorical encoding completed")
        return df_encoded
    
    def preprocess_pipeline(self, df, target_column='diagnosis', 
                          imputation_strategy='iterative_enhanced',
                          normalization_method='robust',
                          balance_method='borderline_smote',
                          feature_selection_method='ensemble',
                          n_features=30,
                          apply_feature_engineering=True):
        """Complete enhanced preprocessing pipeline"""
        print("Starting enhanced preprocessing pipeline...")
        
        # Step 1: Standardize column names
        df_processed = self.standardize_column_names(df)
        
        # Step 2: Create diagnosis groups
        df_processed = self.create_diagnosis_groups(df_processed)
        
        # Step 3: Advanced feature engineering
        if apply_feature_engineering:
            advanced_features = self.feature_engineer.create_advanced_features(df_processed)
            if not advanced_features.empty:
                df_processed = pd.concat([df_processed, advanced_features], axis=1)
                print("Advanced feature engineering completed")
        
        # Step 4: Handle missing values
        df_processed = self.advanced_missing_value_handling(df_processed, strategy='knn_enhanced')
        
        # Step 5: Encode categorical variables
        df_processed = self.encode_categorical_variables(df_processed)
        
        # Step 6: Separate features and target
        if target_column in df_processed.columns:
            X = df_processed.drop(columns=[target_column])
            y = df_processed[target_column]
        else:
            raise ValueError(f"Target column '{target_column}' not found")
        
        # Remove non-numeric columns that can't be normalized
        non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns
        if len(non_numeric_cols) > 0:
            print(f"Removing non-numeric columns: {list(non_numeric_cols)}")
            X = X.select_dtypes(include=[np.number])
        
        # Encode target variable if it's categorical
        if y.dtype == 'object':
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y = le.fit_transform(y)
            self.label_encoder = le
        
        # Step 7: Advanced normalization
        X_normalized = self.advanced_normalization(X, method=normalization_method)
        
        # Final NaN check and fill
        if np.isnan(X_normalized).any():
            print("Filling remaining NaN values with median...")
            from sklearn.impute import SimpleImputer
            final_imputer = SimpleImputer(strategy='median')
            X_normalized = final_imputer.fit_transform(X_normalized)
        
        # Step 8: Advanced class balancing
        X_balanced, y_balanced = self.advanced_class_balancing(X_normalized, y, method=balance_method)
        
        # Step 9: Advanced feature selection
        selected_indices, feature_scores = self.feature_selector.select_features(
            X_balanced, y_balanced, method=feature_selection_method, k=n_features
        )
        
        X_selected = X_balanced[:, selected_indices]
        
        # Convert back to DataFrame
        feature_names = [X.columns[i] for i in selected_indices]
        X_selected = pd.DataFrame(X_selected, columns=feature_names)
        
        print("Enhanced preprocessing pipeline completed!")
        print(f"Final dataset shape: {X_selected.shape}")
        print(f"Selected features: {feature_names}")
        
        return X_selected, y_balanced, df_processed
    
    def split_data(self, X, y, test_size=0.2, random_state=42, stratify=True):
        """Split data into train and test sets"""
        from sklearn.model_selection import train_test_split
        
        if stratify:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
        
        return X_train, X_test, y_train, y_test
    
    def plot_feature_importance(self, feature_names, feature_scores):
        """Plot feature importance scores"""
        plt.figure(figsize=(12, 8))
        
        # Sort features by importance
        sorted_indices = np.argsort(feature_scores)[::-1]
        sorted_features = [feature_names[i] for i in sorted_indices]
        sorted_scores = feature_scores[sorted_indices]
        
        # Plot top 20 features
        top_n = min(20, len(sorted_features))
        plt.barh(range(top_n), sorted_scores[:top_n])
        plt.yticks(range(top_n), sorted_features[:top_n])
        plt.xlabel('Feature Importance Score')
        plt.title('Top Feature Importance Scores')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()

def main():
    """Example usage of enhanced preprocessor"""
    print("Enhanced Data Preprocessor with Advanced Feature Engineering")
    print("Implements cutting-edge techniques for maximum feature quality")

if __name__ == "__main__":
    main()
