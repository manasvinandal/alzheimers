"""
Create sample datasets based on the structure of real Kaggle Alzheimer's datasets
This provides a fallback when Kaggle API is not available
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

class SampleDatasetCreator:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
    
    def create_oasis_dataset(self):
        """Create OASIS cross-sectional dataset based on jboysen/mri-and-alzheimers"""
        print("Creating OASIS cross-sectional dataset...")
        
        n_samples = 416
        
        # Generate realistic data based on OASIS characteristics
        np.random.seed(42)
        
        # Age (18-96, mean around 77)
        age = np.random.normal(77, 8, n_samples)
        age = np.clip(age, 18, 96)
        
        # Education (years, 1-23, mean around 14)
        education = np.random.normal(14, 3.5, n_samples)
        education = np.clip(education, 1, 23)
        
        # SES (1-5, mean around 2.5)
        ses = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.1, 0.3, 0.4, 0.15, 0.05])
        
        # MMSE (0-30, higher is better)
        mmse = np.random.normal(27, 3, n_samples)
        mmse = np.clip(mmse, 0, 30)
        
        # CDR (0-3, higher is worse)
        cdr = np.random.choice([0, 0.5, 1, 2, 3], size=n_samples, p=[0.6, 0.2, 0.15, 0.04, 0.01])
        
        # eTIV (estimated total intracranial volume)
        etiv = np.random.normal(1500, 150, n_samples)
        
        # nWBV (normalized whole brain volume)
        nwbv = np.random.normal(0.75, 0.05, n_samples)
        nwbv = np.clip(nwbv, 0.4, 0.9)
        
        # ASF (Atlas Scaling Factor)
        asf = np.random.normal(1.2, 0.1, n_samples)
        
        # Gender (0=Male, 1=Female)
        gender = np.random.choice([0, 1], size=n_samples, p=[0.45, 0.55])
        
        # Handedness (0=Right, 1=Left)
        handedness = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
        
        # Create diagnosis based on MMSE and CDR
        diagnosis = []
        for i in range(n_samples):
            if mmse[i] >= 27 and cdr[i] == 0:
                diagnosis.append('Nondemented')
            elif mmse[i] >= 24 and cdr[i] <= 0.5:
                diagnosis.append('Demented')
            else:
                diagnosis.append('Demented')
        
        # Create DataFrame
        df = pd.DataFrame({
            'ID': range(1, n_samples + 1),
            'M/F': ['M' if g == 0 else 'F' for g in gender],
            'Hand': ['R' if h == 0 else 'L' for h in handedness],
            'Age': age,
            'EDUC': education,
            'SES': ses,
            'MMSE': mmse,
            'CDR': cdr,
            'eTIV': etiv,
            'nWBV': nwbv,
            'ASF': asf,
            'Group': diagnosis
        })
        
        # Save dataset
        file_path = os.path.join(self.data_dir, 'oasis_cross_sectional.csv')
        df.to_csv(file_path, index=False)
        print(f"✓ OASIS dataset created: {file_path}")
        return df
    
    def create_alzheimer_features_dataset(self):
        """Create Alzheimer features dataset based on brsdincer/alzheimer-features"""
        print("Creating Alzheimer features dataset...")
        
        n_samples = 150
        
        np.random.seed(43)
        
        # Generate data with more realistic patterns
        # MMSE scores
        mmse_normal = np.random.normal(28, 1.5, 50)
        mmse_mci = np.random.normal(24, 2.5, 50)
        mmse_ad = np.random.normal(18, 3.5, 50)
        mmse = np.concatenate([mmse_normal, mmse_mci, mmse_ad])
        mmse = np.clip(mmse, 0, 30)
        
        # CDR scores
        cdr_normal = np.random.choice([0, 0.5], size=50, p=[0.9, 0.1])
        cdr_mci = np.random.choice([0.5, 1], size=50, p=[0.6, 0.4])
        cdr_ad = np.random.choice([1, 2, 3], size=50, p=[0.3, 0.5, 0.2])
        cdr = np.concatenate([cdr_normal, cdr_mci, cdr_ad])
        
        # Age
        age_normal = np.random.normal(68, 6, 50)
        age_mci = np.random.normal(74, 5, 50)
        age_ad = np.random.normal(79, 4, 50)
        age = np.concatenate([age_normal, age_mci, age_ad])
        age = np.clip(age, 50, 90)
        
        # Education
        education = np.random.normal(12, 3, n_samples)
        education = np.clip(education, 0, 20)
        
        # SES
        ses = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1])
        
        # eTIV
        etiv = np.random.normal(1500, 150, n_samples)
        
        # nWBV
        nwbv_normal = np.random.normal(0.78, 0.04, 50)
        nwbv_mci = np.random.normal(0.72, 0.05, 50)
        nwbv_ad = np.random.normal(0.65, 0.06, 50)
        nwbv = np.concatenate([nwbv_normal, nwbv_mci, nwbv_ad])
        nwbv = np.clip(nwbv, 0.4, 0.9)
        
        # Gender
        gender = np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5])
        
        # Diagnosis
        diagnosis = ['Normal'] * 50 + ['MCI'] * 50 + ['AD'] * 50
        
        df = pd.DataFrame({
            'MMSE': mmse,
            'CDR': cdr,
            'Age': age,
            'Education': education,
            'SES': ses,
            'eTIV': etiv,
            'nWBV': nwbv,
            'Gender': gender,
            'Dementia': diagnosis
        })
        
        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        file_path = os.path.join(self.data_dir, 'alzheimer_features.csv')
        df.to_csv(file_path, index=False)
        print(f"✓ Alzheimer features dataset created: {file_path}")
        return df
    
    def create_rabie_dataset(self):
        """Create Rabie El Kharoua dataset"""
        print("Creating Rabie El Kharoua dataset...")
        
        n_samples = 1000
        
        np.random.seed(44)
        
        # Generate longitudinal-like data
        # MMSE scores with decline over time
        mmse_baseline = np.random.normal(28, 2, n_samples)
        mmse_followup = mmse_baseline - np.random.normal(2, 1, n_samples)
        mmse = np.clip(np.concatenate([mmse_baseline, mmse_followup]), 0, 30)
        
        # CDR scores
        cdr_baseline = np.random.choice([0, 0.5], size=n_samples, p=[0.8, 0.2])
        cdr_followup = cdr_baseline + np.random.choice([0, 0.5, 1], size=n_samples, p=[0.6, 0.3, 0.1])
        cdr = np.concatenate([cdr_baseline, cdr_followup])
        cdr = np.clip(cdr, 0, 3)
        
        # Age
        age = np.random.normal(72, 8, n_samples * 2)
        age = np.clip(age, 50, 90)
        
        # Education
        education = np.random.normal(13, 3, n_samples * 2)
        education = np.clip(education, 0, 20)
        
        # Gender
        gender = np.random.choice([0, 1], size=n_samples * 2, p=[0.45, 0.55])
        
        # Diagnosis
        diagnosis = []
        for i in range(n_samples * 2):
            if mmse[i] >= 27 and cdr[i] == 0:
                diagnosis.append('Nondemented')
            elif mmse[i] >= 24 and cdr[i] <= 0.5:
                diagnosis.append('MCI')
            else:
                diagnosis.append('Demented')
        
        df = pd.DataFrame({
            'MMSE': mmse,
            'CDR': cdr,
            'Age': age,
            'Education': education,
            'Gender': gender,
            'Group': diagnosis
        })
        
        file_path = os.path.join(self.data_dir, 'rabie_alzheimer_dataset.csv')
        df.to_csv(file_path, index=False)
        print(f"✓ Rabie dataset created: {file_path}")
        return df
    
    def create_samiatisha_dataset(self):
        """Create sami atisha prediction dataset"""
        print("Creating sami atisha prediction dataset...")
        
        n_samples = 200
        
        np.random.seed(45)
        
        # Generate clean, small dataset
        mmse = np.random.normal(25, 4, n_samples)
        mmse = np.clip(mmse, 0, 30)
        
        cdr = np.random.choice([0, 0.5, 1, 2], size=n_samples, p=[0.4, 0.3, 0.2, 0.1])
        
        age = np.random.normal(70, 10, n_samples)
        age = np.clip(age, 50, 85)
        
        education = np.random.normal(12, 3, n_samples)
        education = np.clip(education, 0, 20)
        
        ses = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1])
        
        gender = np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5])
        
        # Diagnosis based on MMSE and CDR
        diagnosis = []
        for i in range(n_samples):
            if mmse[i] >= 27 and cdr[i] == 0:
                diagnosis.append('Normal')
            elif mmse[i] >= 24 and cdr[i] <= 0.5:
                diagnosis.append('MCI')
            else:
                diagnosis.append('AD')
        
        df = pd.DataFrame({
            'MMSE': mmse,
            'CDR': cdr,
            'Age': age,
            'Education': education,
            'SES': ses,
            'Gender': gender,
            'Class': diagnosis
        })
        
        file_path = os.path.join(self.data_dir, 'samiatisha_prediction.csv')
        df.to_csv(file_path, index=False)
        print(f"✓ Sami atisha dataset created: {file_path}")
        return df
    
    def create_all_datasets(self):
        """Create all sample datasets"""
        print("="*80)
        print("CREATING SAMPLE ALZHEIMER'S DISEASE DATASETS")
        print("="*80)
        
        datasets = {}
        
        # Create each dataset
        datasets['oasis'] = self.create_oasis_dataset()
        datasets['alzheimer_features'] = self.create_alzheimer_features_dataset()
        datasets['rabie'] = self.create_rabie_dataset()
        datasets['samiatisha'] = self.create_samiatisha_dataset()
        
        # Combine all datasets
        print("\n" + "="*60)
        print("COMBINING ALL DATASETS")
        print("="*60)
        
        combined_dfs = []
        
        for name, df in datasets.items():
            print(f"\nProcessing {name}:")
            print(f"  Shape: {df.shape}")
            print(f"  Columns: {list(df.columns)}")
            
            # Add dataset source
            df['dataset_source'] = name
            
            # Standardize column names
            df_standardized = self.standardize_column_names(df)
            
            # Keep relevant columns
            relevant_cols = ['mmse', 'cdr', 'age', 'education', 'ses', 'gender', 
                           'etiv', 'nwbv', 'asf', 'handedness', 'diagnosis', 'dataset_source']
            available_cols = [col for col in relevant_cols if col in df_standardized.columns]
            
            if len(available_cols) >= 3:
                df_filtered = df_standardized[available_cols].copy()
                combined_dfs.append(df_filtered)
                print(f"  ✓ Added {len(df_filtered)} samples")
            else:
                print(f"  ✗ Skipped - insufficient features")
        
        if combined_dfs:
            combined_data = pd.concat(combined_dfs, ignore_index=True)
            print(f"\n✓ Combined dataset created!")
            print(f"  Total shape: {combined_data.shape}")
            print(f"  Columns: {list(combined_data.columns)}")
            print(f"  Dataset sources: {combined_data['dataset_source'].value_counts().to_dict()}")
            
            # Save combined dataset
            combined_path = os.path.join(self.data_dir, 'combined_alzheimer_datasets.csv')
            combined_data.to_csv(combined_path, index=False)
            print(f"  ✓ Saved to: {combined_path}")
            
            return combined_data
        else:
            print("✗ No valid datasets created!")
            return None
    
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
            'Class': 'diagnosis'
        }
        
        df_standardized = df.copy()
        for old_name, new_name in column_mapping.items():
            if old_name in df_standardized.columns:
                df_standardized = df_standardized.rename(columns={old_name: new_name})
        
        return df_standardized

def main():
    """Main function to create sample datasets"""
    creator = SampleDatasetCreator()
    combined_data = creator.create_all_datasets()
    
    if combined_data is not None:
        print("\n" + "="*80)
        print("SAMPLE DATASETS CREATED SUCCESSFULLY!")
        print("="*80)
        print(f"Combined dataset saved to: data/combined_alzheimer_datasets.csv")
        print(f"Total samples: {len(combined_data)}")
        print(f"Features: {list(combined_data.columns)}")
        print(f"Diagnosis distribution:")
        print(combined_data['diagnosis'].value_counts())
        
        return combined_data
    else:
        print("Failed to create sample datasets!")
        return None

if __name__ == "__main__":
    combined_data = main()
