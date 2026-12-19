"""
Advanced Data Preprocessing Pipeline for Maximum Accuracy
Implements cutting-edge techniques for optimal feature quality
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer, QuantileTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE, SelectFromModel
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.decomposition import PCA, FastICA
from sklearn.manifold import TSNE
from sklearn.feature_selection import VarianceThreshold
from sklearn.cluster import KMeans
from imblearn.over_sampling import SMOTE, SMOTENC, ADASYN, BorderlineSMOTE, SVMSMOTE
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class AdvancedAlzheimerDataPreprocessor:
    def __init__(self):
        self.scaler = None
        self.label_encoders = {}
        self.imputers = {}
        self.feature_selector = None
        self.smote = None
        self.selected_features = None
        self.feature_engineering = {}
        self.pca = None
        self.ica = None
        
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
            'ASF': 'asf',
            'Hand': 'handedness',
            'Group': 'diagnosis',
            'Dementia': 'diagnosis',
            'Class': 'diagnosis',
            'Converted': 'diagnosis',
            'Stable': 'diagnosis'
        }
        
        df_standardized = df.copy()
        for old_name, new_name in column_mapping.items():
            if old_name in df_standardized.columns:
                df_standardized = df_standardized.rename(columns={old_name: new_name})
        
        return df_standardized
    
    def advanced_feature_engineering(self, df):
        """Create advanced features for maximum classification performance"""
        df_engineered = df.copy()
        
        # Original features
        if 'mmse' in df_engineered.columns and 'education' in df_engineered.columns:
            df_engineered['mmse_education_adj'] = df_engineered['mmse'] / (df_engineered['education'] + 1)
            df_engineered['mmse_education_interaction'] = df_engineered['mmse'] * df_engineered['education']
        
        if 'age' in df_engineered.columns and 'mmse' in df_engineered.columns:
            df_engineered['mmse_age_adj'] = df_engineered['mmse'] / (df_engineered['age'] / 65)
            df_engineered['age_mmse_interaction'] = df_engineered['age'] * df_engineered['mmse']
        
        if 'cdr' in df_engineered.columns and 'mmse' in df_engineered.columns:
            df_engineered['cognitive_score'] = df_engineered['mmse'] - (df_engineered['cdr'] * 10)
            df_engineered['cdr_mmse_ratio'] = df_engineered['cdr'] / (df_engineered['mmse'] + 1)
        
        if 'etiv' in df_engineered.columns and 'nwbv' in df_engineered.columns:
            df_engineered['brain_volume_ratio'] = df_engineered['nwbv'] / df_engineered['etiv']
            df_engineered['brain_atrophy'] = 1 - df_engineered['nwbv']
            df_engineered['etiv_nwbv_product'] = df_engineered['etiv'] * df_engineered['nwbv']
        
        # Advanced composite scores
        if all(col in df_engineered.columns for col in ['mmse', 'cdr', 'age', 'education']):
            # Dementia Risk Score
            df_engineered['dementia_risk_score'] = (
                (30 - df_engineered['mmse']) * 0.4 +
                df_engineered['cdr'] * 0.3 +
                (df_engineered['age'] - 65) * 0.01 +
                (20 - df_engineered['education']) * 0.01
            )
            
            # Cognitive Decline Index
            df_engineered['cognitive_decline_index'] = (
                df_engineered['cdr'] * 10 +
                (30 - df_engineered['mmse']) * 0.5 +
                df_engineered['age'] * 0.1
            )
        
        # Polynomial features for key variables
        if 'mmse' in df_engineered.columns:
            df_engineered['mmse_squared'] = df_engineered['mmse'] ** 2
            df_engineered['mmse_log'] = np.log(df_engineered['mmse'] + 1)
        
        if 'age' in df_engineered.columns:
            df_engineered['age_squared'] = df_engineered['age'] ** 2
            df_engineered['age_log'] = np.log(df_engineered['age'])
        
        # Statistical features
        if 'mmse' in df_engineered.columns and 'cdr' in df_engineered.columns:
            df_engineered['mmse_cdr_std'] = np.sqrt(df_engineered['mmse'] ** 2 + df_engineered['cdr'] ** 2)
            df_engineered['mmse_cdr_mean'] = (df_engineered['mmse'] + df_engineered['cdr'] * 10) / 2
        
        # Create advanced categorical features
        if 'age' in df_engineered.columns:
            df_engineered['age_group_advanced'] = pd.cut(df_engineered['age'], 
                                                       bins=[0, 60, 70, 80, 90, 100], 
                                                       labels=['young', 'middle_aged', 'elderly', 'old', 'very_old'])
        
        if 'education' in df_engineered.columns:
            df_engineered['education_group_advanced'] = pd.cut(df_engineered['education'], 
                                                             bins=[0, 6, 12, 16, 20, 25], 
                                                             labels=['low', 'medium', 'high', 'very_high', 'expert'])
        
        # Risk stratification
        if all(col in df_engineered.columns for col in ['mmse', 'cdr', 'age', 'education']):
            conditions = [
                (df_engineered['mmse'] >= 28) & (df_engineered['cdr'] == 0) & (df_engineered['age'] < 70),
                (df_engineered['mmse'] >= 24) & (df_engineered['cdr'] <= 0.5) & (df_engineered['age'] < 80),
                (df_engineered['mmse'] < 24) | (df_engineered['cdr'] >= 1) | (df_engineered['age'] >= 80)
            ]
            choices = ['low_risk', 'medium_risk', 'high_risk']
            df_engineered['advanced_risk_category'] = np.select(conditions, choices, default='unknown')
        
        return df_engineered
    
    def advanced_missing_value_handling(self, df, strategy='iterative_enhanced'):
        """Advanced missing value imputation with multiple strategies"""
        df_clean = df.copy()
        
        # Identify numerical and categorical columns
        numerical_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df_clean.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Remove target variable from imputation
        if 'diagnosis' in numerical_cols:
            numerical_cols.remove('diagnosis')
        if 'diagnosis' in categorical_cols:
            categorical_cols.remove('diagnosis')
        
        print(f"Numerical columns: {numerical_cols}")
        print(f"Categorical columns: {categorical_cols}")
        
        # Advanced imputation for numerical columns
        if numerical_cols:
            if strategy == 'iterative_enhanced':
                imputer_num = IterativeImputer(
                    random_state=42, 
                    max_iter=20,
                    initial_strategy='median',
                    imputation_order='ascending'
                )
            elif strategy == 'knn_enhanced':
                imputer_num = KNNImputer(n_neighbors=7, weights='distance')
            elif strategy == 'iterative':
                imputer_num = IterativeImputer(random_state=42, max_iter=10)
            else:
                imputer_num = SimpleImputer(strategy='median')
            
            df_clean[numerical_cols] = imputer_num.fit_transform(df_clean[numerical_cols])
            self.imputers['numerical'] = imputer_num
        
        # Impute categorical columns
        if categorical_cols:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            df_clean[categorical_cols] = imputer_cat.fit_transform(df_clean[categorical_cols])
            self.imputers['categorical'] = imputer_cat
        
        print(f"Missing values after imputation: {df_clean.isnull().sum().sum()}")
        return df_clean
    
    def advanced_encoding(self, df):
        """Advanced categorical variable encoding"""
        df_encoded = df.copy()
        
        categorical_cols = df_encoded.select_dtypes(include=['object', 'category']).columns.tolist()
        if 'diagnosis' in categorical_cols:
            categorical_cols.remove('diagnosis')
        
        for col in categorical_cols:
            if df_encoded[col].nunique() > 20:
                # High cardinality - use target encoding
                target_means = df_encoded.groupby(col)['diagnosis'].apply(lambda x: len(x))
                df_encoded[f'{col}_encoded'] = df_encoded[col].map(target_means)
                df_encoded = df_encoded.drop(columns=[col])
            elif df_encoded[col].nunique() > 10:
                # Medium cardinality - use frequency encoding
                freq_encoding = df_encoded[col].value_counts().to_dict()
                df_encoded[f'{col}_freq'] = df_encoded[col].map(freq_encoding)
                df_encoded = df_encoded.drop(columns=[col])
            else:
                # Low cardinality - use label encoding
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le
        
        return df_encoded
    
    def advanced_normalization(self, df, method='quantile'):
        """Advanced feature normalization with multiple methods"""
        df_normalized = df.copy()
        
        # Identify feature columns (exclude target)
        feature_cols = [col for col in df_normalized.columns if col != 'diagnosis']
        
        if method == 'quantile':
            self.scaler = QuantileTransformer(output_distribution='normal', random_state=42)
        elif method == 'robust':
            self.scaler = RobustScaler()
        elif method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        elif method == 'power':
            self.scaler = PowerTransformer(method='yeo-johnson', standardize=True)
        else:
            raise ValueError("Method must be 'quantile', 'robust', 'standard', 'minmax', or 'power'")
        
        df_normalized[feature_cols] = self.scaler.fit_transform(df_normalized[feature_cols])
        
        return df_normalized
    
    def advanced_class_balancing(self, X, y, method='svm_smote'):
        """Advanced class balancing techniques"""
        print(f"Original class distribution:\n{y.value_counts()}")
        
        if method == 'svm_smote':
            self.smote = SVMSMOTE(random_state=42)
        elif method == 'borderline_smote':
            self.smote = BorderlineSMOTE(random_state=42)
        elif method == 'adasyn':
            self.smote = ADASYN(random_state=42)
        elif method == 'smoteenn':
            self.smote = SMOTEENN(random_state=42)
        elif method == 'smotetomek':
            self.smote = SMOTETomek(random_state=42)
        elif method == 'smote':
            # Check if we have categorical features
            categorical_features = []
            for i, col in enumerate(X.columns):
                if X[col].dtype == 'object' or X[col].nunique() < 10:
                    categorical_features.append(i)
            
            if categorical_features:
                self.smote = SMOTENC(categorical_features=categorical_features, random_state=42)
            else:
                self.smote = SMOTE(random_state=42)
        else:
            raise ValueError("Method must be 'svm_smote', 'borderline_smote', 'adasyn', 'smoteenn', 'smotetomek', or 'smote'")
        
        X_resampled, y_resampled = self.smote.fit_resample(X, y)
        
        print(f"Resampled class distribution:\n{pd.Series(y_resampled).value_counts()}")
        
        return X_resampled, y_resampled
    
    def advanced_feature_selection(self, X, y, method='ensemble_advanced', n_features=20):
        """Advanced feature selection with multiple techniques"""
        if method == 'ensemble_advanced':
            # Use ensemble of multiple feature selection methods
            selected_features = set(X.columns)
            
            # 1. Variance threshold
            var_selector = VarianceThreshold(threshold=0.01)
            var_mask = var_selector.fit(X).get_support()
            var_features = X.columns[var_mask]
            selected_features = selected_features.intersection(set(var_features))
            
            # 2. Random Forest feature importance
            rf_selector = SelectFromModel(RandomForestClassifier(n_estimators=200, random_state=42))
            rf_selector.fit(X, y)
            rf_mask = rf_selector.get_support()
            rf_features = X.columns[rf_mask]
            selected_features = selected_features.intersection(set(rf_features))
            
            # 3. Extra Trees feature importance
            et_selector = SelectFromModel(ExtraTreesClassifier(n_estimators=200, random_state=42))
            et_selector.fit(X, y)
            et_mask = et_selector.get_support()
            et_features = X.columns[et_mask]
            selected_features = selected_features.intersection(set(et_features))
            
            # 4. Mutual information
            if len(selected_features) > 0:
                mi_selector = SelectKBest(score_func=mutual_info_classif, k=min(n_features, len(selected_features)))
                mi_selector.fit(X[list(selected_features)], y)
                mi_mask = mi_selector.get_support()
                mi_features = np.array(list(selected_features))[mi_mask]
                selected_features = set(mi_features)
            
            # 5. F-score
            if len(selected_features) > 0:
                f_selector = SelectKBest(score_func=f_classif, k=min(n_features, len(selected_features)))
                f_selector.fit(X[list(selected_features)], y)
                f_mask = f_selector.get_support()
                f_features = np.array(list(selected_features))[f_mask]
                selected_features = set(f_features)
            
            self.selected_features = list(selected_features)
            X_selected = X[list(selected_features)]
            
        elif method == 'rfe_advanced':
            # Recursive Feature Elimination with cross-validation
            estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            selector = RFE(estimator, n_features_to_select=n_features, step=1)
            X_selected = selector.fit_transform(X, y)
            self.selected_features = X.columns[selector.support_].tolist()
            
        elif method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=n_features)
            X_selected = selector.fit_transform(X, y)
            self.selected_features = X.columns[selector.get_support()].tolist()
            
        else:
            raise ValueError("Method must be 'ensemble_advanced', 'rfe_advanced', or 'mutual_info'")
        
        self.feature_selector = selector if 'selector' in locals() else None
        
        print(f"Selected features: {self.selected_features}")
        
        return pd.DataFrame(X_selected, columns=self.selected_features, index=X.index)
    
    def create_diagnosis_groups(self, df):
        """Create standardized diagnosis groups"""
        df_grouped = df.copy()
        
        if 'diagnosis' in df_grouped.columns:
            # Map various diagnosis labels to standard groups
            diagnosis_mapping = {
                'Nondemented': 'Normal',
                'Demented': 'AD',
                'AD': 'AD',
                'MCI': 'MCI',
                'CN': 'Normal',
                'MCI': 'MCI',
                'AD': 'AD',
                'Normal': 'Normal',
                'Control': 'Normal',
                'Patient': 'AD',
                'Converted': 'MCI',
                'Stable': 'Normal'
            }
            
            # Apply mapping
            df_grouped['diagnosis'] = df_grouped['diagnosis'].map(diagnosis_mapping)
            
            # Handle any unmapped values
            df_grouped['diagnosis'] = df_grouped['diagnosis'].fillna('Unknown')
            
            print(f"Diagnosis distribution:\n{df_grouped['diagnosis'].value_counts()}")
        
        return df_grouped
    
    def preprocess_pipeline(self, df, target_column='diagnosis', 
                          imputation_strategy='iterative_enhanced',
                          normalization_method='quantile',
                          balance_method='svm_smote',
                          feature_selection_method='ensemble_advanced',
                          n_features=20,
                          apply_feature_engineering=True):
        """Complete advanced preprocessing pipeline"""
        print("Starting advanced preprocessing pipeline...")
        
        # Step 1: Standardize column names
        df_processed = self.standardize_column_names(df)
        
        # Step 2: Create diagnosis groups
        df_processed = self.create_diagnosis_groups(df_processed)
        
        # Step 3: Advanced feature engineering
        if apply_feature_engineering:
            df_processed = self.advanced_feature_engineering(df_processed)
            print("Advanced feature engineering completed")
        
        # Step 4: Handle missing values
        df_processed = self.advanced_missing_value_handling(df_processed, strategy=imputation_strategy)
        
        # Step 5: Encode categorical variables
        df_processed = self.advanced_encoding(df_processed)
        
        # Step 6: Separate features and target
        if target_column in df_processed.columns:
            X = df_processed.drop(columns=[target_column])
            y = df_processed[target_column]
        else:
            raise ValueError(f"Target column '{target_column}' not found")
        
        # Step 7: Advanced normalization
        X_normalized = self.advanced_normalization(X, method=normalization_method)
        
        # Step 8: Advanced class balancing
        X_balanced, y_balanced = self.advanced_class_balancing(X_normalized, y, method=balance_method)
        
        # Step 9: Advanced feature selection
        X_selected = self.advanced_feature_selection(X_balanced, y_balanced, 
                                                   method=feature_selection_method, 
                                                   n_features=n_features)
        
        print("Advanced preprocessing pipeline completed!")
        
        return X_selected, y_balanced, df_processed
    
    def split_data(self, X, y, test_size=0.3, random_state=42, stratify=True):
        """Split data into training and testing sets"""
        if stratify:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, 
                stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
        
        print(f"Training set shape: {X_train.shape}")
        print(f"Test set shape: {X_test.shape}")
        print(f"Training class distribution:\n{y_train.value_counts()}")
        print(f"Test class distribution:\n{y_test.value_counts()}")
        
        return X_train, X_test, y_train, y_test

def main():
    """Example usage of the advanced preprocessor"""
    print("Advanced Data Preprocessing Pipeline Ready!")
    print("Use preprocessor.preprocess_pipeline(df) to process your data")

if __name__ == "__main__":
    main()
