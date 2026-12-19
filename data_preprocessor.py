"""
Data Preprocessing Pipeline for Alzheimer's Disease Classification
Handles missing values, normalization, class imbalance, and feature selection
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.combine import SMOTEENN, SMOTETomek
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class AlzheimerDataPreprocessor:
    def __init__(self):
        self.scaler = None
        self.label_encoders = {}
        self.imputers = {}
        self.feature_selector = None
        self.smote = None
        self.selected_features = None
        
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
            'Class': 'diagnosis'
        }
        
        df_standardized = df.copy()
        for old_name, new_name in column_mapping.items():
            if old_name in df_standardized.columns:
                df_standardized = df_standardized.rename(columns={old_name: new_name})
        
        return df_standardized
    
    def handle_missing_values(self, df, strategy='auto'):
        """Handle missing values using appropriate imputation strategies"""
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
        
        # Impute numerical columns
        if numerical_cols:
            if strategy == 'auto':
                # Use KNN for numerical features
                imputer_num = KNNImputer(n_neighbors=5)
                df_clean[numerical_cols] = imputer_num.fit_transform(df_clean[numerical_cols])
                self.imputers['numerical'] = imputer_num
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
        """Encode categorical variables"""
        df_encoded = df.copy()
        
        categorical_cols = df_encoded.select_dtypes(include=['object', 'category']).columns.tolist()
        if 'diagnosis' in categorical_cols:
            categorical_cols.remove('diagnosis')
        
        for col in categorical_cols:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            self.label_encoders[col] = le
        
        return df_encoded
    
    def normalize_features(self, df, method='standard'):
        """Normalize features using StandardScaler or MinMaxScaler"""
        df_normalized = df.copy()
        
        # Identify feature columns (exclude target)
        feature_cols = [col for col in df_normalized.columns if col != 'diagnosis']
        
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError("Method must be 'standard' or 'minmax'")
        
        df_normalized[feature_cols] = self.scaler.fit_transform(df_normalized[feature_cols])
        
        return df_normalized
    
    def address_class_imbalance(self, X, y, method='smote'):
        """Address class imbalance using SMOTE or other techniques"""
        print(f"Original class distribution:\n{y.value_counts()}")
        
        if method == 'smote':
            # Check if we have categorical features
            categorical_features = []
            for i, col in enumerate(X.columns):
                if X[col].dtype == 'object' or X[col].nunique() < 10:
                    categorical_features.append(i)
            
            if categorical_features:
                self.smote = SMOTENC(categorical_features=categorical_features, random_state=42)
            else:
                self.smote = SMOTE(random_state=42)
        
        elif method == 'smoteenn':
            self.smote = SMOTEENN(random_state=42)
        elif method == 'smotetomek':
            self.smote = SMOTETomek(random_state=42)
        else:
            raise ValueError("Method must be 'smote', 'smoteenn', or 'smotetomek'")
        
        X_resampled, y_resampled = self.smote.fit_resample(X, y)
        
        print(f"Resampled class distribution:\n{pd.Series(y_resampled).value_counts()}")
        
        return X_resampled, y_resampled
    
    def select_features(self, X, y, method='mutual_info', k=10):
        """Select most important features"""
        if method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
        elif method == 'f_classif':
            selector = SelectKBest(score_func=f_classif, k=k)
        else:
            raise ValueError("Method must be 'mutual_info' or 'f_classif'")
        
        X_selected = selector.fit_transform(X, y)
        self.feature_selector = selector
        self.selected_features = X.columns[selector.get_support()].tolist()
        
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
                'Patient': 'AD'
            }
            
            # Apply mapping
            df_grouped['diagnosis'] = df_grouped['diagnosis'].map(diagnosis_mapping)
            
            # Handle any unmapped values
            df_grouped['diagnosis'] = df_grouped['diagnosis'].fillna('Unknown')
            
            print(f"Diagnosis distribution:\n{df_grouped['diagnosis'].value_counts()}")
        
        return df_grouped
    
    def preprocess_pipeline(self, df, target_column='diagnosis', 
                          imputation_strategy='auto',
                          normalization_method='standard',
                          balance_method='smote',
                          feature_selection_method='mutual_info',
                          n_features=10):
        """Complete preprocessing pipeline"""
        print("Starting preprocessing pipeline...")
        
        # Step 1: Standardize column names
        df_processed = self.standardize_column_names(df)
        
        # Step 2: Create diagnosis groups
        df_processed = self.create_diagnosis_groups(df_processed)
        
        # Step 3: Handle missing values
        df_processed = self.handle_missing_values(df_processed, strategy=imputation_strategy)
        
        # Step 4: Encode categorical variables
        df_processed = self.encode_categorical_variables(df_processed)
        
        # Step 5: Separate features and target
        if target_column in df_processed.columns:
            X = df_processed.drop(columns=[target_column])
            y = df_processed[target_column]
        else:
            raise ValueError(f"Target column '{target_column}' not found")
        
        # Step 6: Normalize features
        X_normalized = self.normalize_features(X, method=normalization_method)
        
        # Step 7: Address class imbalance
        X_balanced, y_balanced = self.address_class_imbalance(X_normalized, y, method=balance_method)
        
        # Step 8: Feature selection
        X_selected = self.select_features(X_balanced, y_balanced, 
                                        method=feature_selection_method, 
                                        k=n_features)
        
        print("Preprocessing pipeline completed!")
        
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
    
    def plot_correlation_matrix(self, X, figsize=(10, 8)):
        """Plot correlation matrix of features"""
        plt.figure(figsize=figsize)
        correlation_matrix = X.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.show()

def main():
    """Example usage of the preprocessor"""
    # This would be called after downloading datasets
    print("Data preprocessing pipeline ready!")
    print("Use preprocessor.preprocess_pipeline(df) to process your data")

if __name__ == "__main__":
    main()
