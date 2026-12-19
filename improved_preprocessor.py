"""
Improved Data Preprocessing Pipeline for Alzheimer's Disease Classification
Enhanced with better feature engineering, advanced imputation, and feature selection
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from imblearn.over_sampling import SMOTE, SMOTENC, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class ImprovedAlzheimerDataPreprocessor:
    def __init__(self):
        self.scaler = None
        self.label_encoders = {}
        self.imputers = {}
        self.feature_selector = None
        self.smote = None
        self.selected_features = None
        self.feature_engineering = {}
        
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
            'ASF': 'asf',  # Atlas Scaling Factor
            'Hand': 'handedness'
        }
        
        df_standardized = df.copy()
        for old_name, new_name in column_mapping.items():
            if old_name in df_standardized.columns:
                df_standardized = df_standardized.rename(columns={old_name: new_name})
        
        return df_standardized
    
    def advanced_feature_engineering(self, df):
        """Create advanced features for better classification"""
        df_engineered = df.copy()
        
        # Create composite scores
        if 'mmse' in df_engineered.columns and 'education' in df_engineered.columns:
            # MMSE adjusted for education
            df_engineered['mmse_education_adj'] = df_engineered['mmse'] / (df_engineered['education'] + 1)
        
        if 'age' in df_engineered.columns and 'mmse' in df_engineered.columns:
            # Age-adjusted MMSE
            df_engineered['mmse_age_adj'] = df_engineered['mmse'] / (df_engineered['age'] / 65)
        
        if 'cdr' in df_engineered.columns and 'mmse' in df_engineered.columns:
            # Combined cognitive score
            df_engineered['cognitive_score'] = df_engineered['mmse'] - (df_engineered['cdr'] * 10)
        
        if 'etiv' in df_engineered.columns and 'nwbv' in df_engineered.columns:
            # Brain volume ratio
            df_engineered['brain_volume_ratio'] = df_engineered['nwbv'] / df_engineered['etiv']
        
        # Create age groups
        if 'age' in df_engineered.columns:
            df_engineered['age_group'] = pd.cut(df_engineered['age'], 
                                              bins=[0, 65, 75, 85, 100], 
                                              labels=['young', 'middle', 'old', 'very_old'])
        
        # Create education groups
        if 'education' in df_engineered.columns:
            df_engineered['education_group'] = pd.cut(df_engineered['education'], 
                                                    bins=[0, 8, 12, 16, 25], 
                                                    labels=['low', 'medium', 'high', 'very_high'])
        
        # Create risk categories
        if all(col in df_engineered.columns for col in ['mmse', 'cdr', 'age']):
            conditions = [
                (df_engineered['mmse'] >= 27) & (df_engineered['cdr'] == 0),
                (df_engineered['mmse'] >= 24) & (df_engineered['cdr'] <= 0.5),
                (df_engineered['mmse'] < 24) | (df_engineered['cdr'] >= 1)
            ]
            choices = ['low_risk', 'medium_risk', 'high_risk']
            df_engineered['risk_category'] = np.select(conditions, choices, default='unknown')
        
        return df_engineered
    
    def advanced_missing_value_handling(self, df, strategy='iterative'):
        """Advanced missing value imputation"""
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
            if strategy == 'iterative':
                imputer_num = IterativeImputer(random_state=42, max_iter=10)
            elif strategy == 'knn':
                imputer_num = KNNImputer(n_neighbors=5)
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
    
    def encode_categorical_variables(self, df):
        """Enhanced categorical variable encoding"""
        df_encoded = df.copy()
        
        categorical_cols = df_encoded.select_dtypes(include=['object', 'category']).columns.tolist()
        if 'diagnosis' in categorical_cols:
            categorical_cols.remove('diagnosis')
        
        for col in categorical_cols:
            if df_encoded[col].nunique() > 10:
                # High cardinality - use target encoding
                target_means = df_encoded.groupby(col)['diagnosis'].apply(lambda x: len(x))
                df_encoded[f'{col}_encoded'] = df_encoded[col].map(target_means)
                df_encoded = df_encoded.drop(columns=[col])
            else:
                # Low cardinality - use label encoding
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le
        
        return df_encoded
    
    def advanced_normalization(self, df, method='robust'):
        """Advanced feature normalization"""
        df_normalized = df.copy()
        
        # Identify feature columns (exclude target)
        feature_cols = [col for col in df_normalized.columns if col != 'diagnosis']
        
        if method == 'robust':
            self.scaler = RobustScaler()
        elif method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        elif method == 'power':
            self.scaler = PowerTransformer(method='yeo-johnson', standardize=True)
        else:
            raise ValueError("Method must be 'robust', 'standard', 'minmax', or 'power'")
        
        df_normalized[feature_cols] = self.scaler.fit_transform(df_normalized[feature_cols])
        
        return df_normalized
    
    def advanced_class_balancing(self, X, y, method='borderline_smote'):
        """Advanced class balancing techniques"""
        print(f"Original class distribution:\n{y.value_counts()}")
        
        if method == 'borderline_smote':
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
            raise ValueError("Method must be 'borderline_smote', 'adasyn', 'smoteenn', 'smotetomek', or 'smote'")
        
        X_resampled, y_resampled = self.smote.fit_resample(X, y)
        
        print(f"Resampled class distribution:\n{pd.Series(y_resampled).value_counts()}")
        
        return X_resampled, y_resampled
    
    def advanced_feature_selection(self, X, y, method='ensemble', n_features=15):
        """Advanced feature selection techniques"""
        if method == 'ensemble':
            # Use ensemble of feature selection methods
            rf_selector = SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42))
            rf_features = rf_selector.fit_transform(X, y)
            rf_selected = X.columns[rf_selector.get_support()].tolist()
            
            # Mutual information
            mi_selector = SelectKBest(score_func=mutual_info_classif, k=min(n_features, len(rf_selected)))
            mi_features = mi_selector.fit_transform(X[rf_selected], y)
            mi_selected = [rf_selected[i] for i in mi_selector.get_support(indices=True)]
            
            # F-score
            f_selector = SelectKBest(score_func=f_classif, k=min(n_features, len(mi_selected)))
            f_features = f_selector.fit_transform(X[mi_selected], y)
            f_selected = [mi_selected[i] for i in f_selector.get_support(indices=True)]
            
            self.selected_features = f_selected
            X_selected = X[f_selected]
            
        elif method == 'rfe':
            # Recursive Feature Elimination
            estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            selector = RFE(estimator, n_features_to_select=n_features)
            X_selected = selector.fit_transform(X, y)
            self.selected_features = X.columns[selector.support_].tolist()
            
        elif method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=n_features)
            X_selected = selector.fit_transform(X, y)
            self.selected_features = X.columns[selector.get_support()].tolist()
            
        elif method == 'f_classif':
            selector = SelectKBest(score_func=f_classif, k=n_features)
            X_selected = selector.fit_transform(X, y)
            self.selected_features = X.columns[selector.get_support()].tolist()
            
        else:
            raise ValueError("Method must be 'ensemble', 'rfe', 'mutual_info', or 'f_classif'")
        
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
                          imputation_strategy='iterative',
                          normalization_method='robust',
                          balance_method='borderline_smote',
                          feature_selection_method='ensemble',
                          n_features=15,
                          apply_feature_engineering=True):
        """Complete improved preprocessing pipeline"""
        print("Starting improved preprocessing pipeline...")
        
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
        df_processed = self.encode_categorical_variables(df_processed)
        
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
        
        print("Improved preprocessing pipeline completed!")
        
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
    
    def plot_feature_importance(self, X, y, top_n=15):
        """Plot feature importance using Random Forest"""
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(data=feature_importance.head(top_n), x='importance', y='feature')
        plt.title(f'Top {top_n} Feature Importance')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.show()
        
        return feature_importance
    
    def plot_correlation_matrix(self, X, figsize=(12, 10)):
        """Plot enhanced correlation matrix"""
        plt.figure(figsize=figsize)
        correlation_matrix = X.corr()
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        
        sns.heatmap(correlation_matrix, 
                   mask=mask,
                   annot=True, 
                   cmap='coolwarm', 
                   center=0,
                   square=True,
                   fmt='.2f')
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.show()
    
    def plot_feature_distributions(self, X, y, figsize=(15, 10)):
        """Plot feature distributions by class"""
        n_features = min(len(X.columns), 6)  # Plot max 6 features
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.ravel()
        
        for i, feature in enumerate(X.columns[:n_features]):
            for class_label in y.unique():
                class_data = X[y == class_label][feature]
                axes[i].hist(class_data, alpha=0.7, label=class_label, bins=20)
            axes[i].set_title(f'Distribution of {feature}')
            axes[i].set_xlabel(feature)
            axes[i].set_ylabel('Frequency')
            axes[i].legend()
        
        plt.tight_layout()
        plt.show()

def main():
    """Example usage of the improved preprocessor"""
    print("Improved Data Preprocessing Pipeline Ready!")
    print("Use preprocessor.preprocess_pipeline(df) to process your data")

if __name__ == "__main__":
    main()
