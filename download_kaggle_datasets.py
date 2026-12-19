"""
Download specific Kaggle datasets for Alzheimer's Disease Classification
Downloads datasets from the provided URLs
"""

import os
import subprocess
import sys
from kaggle.api.kaggle_api_extended import KaggleApi
import pandas as pd
import zipfile
import warnings
warnings.filterwarnings('ignore')

class KaggleDatasetDownloader:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.api = KaggleApi()
        
        # Create data directory if it doesn't exist
        os.makedirs(data_dir, exist_ok=True)
        
        # Dataset configurations based on the provided URLs
        self.datasets = {
            'mri_and_alzheimers': {
                'dataset': 'jboysen/mri-and-alzheimers',
                'description': 'MRI and Alzheimers (OASIS Cross-sectional)',
                'url': 'https://www.kaggle.com/datasets/jboysen/mri-and-alzheimers/data'
            },
            'alzheimer_features': {
                'dataset': 'brsdincer/alzheimer-features',
                'description': 'Alzheimer Features by brsdincer',
                'url': 'https://www.kaggle.com/datasets/brsdincer/alzheimer-features'
            },
            'alzheimers_disease_dataset': {
                'dataset': 'rabieelkharoua/alzheimers-disease-dataset',
                'description': 'Alzheimer\'s Disease Dataset by Rabie El Kharoua',
                'url': 'https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset'
            },
            'alzheimer_features_prediction': {
                'dataset': 'samiatisha/alzheimer-features-prediction',
                'description': 'Alzheimer Features Prediction by sami atisha',
                'url': 'https://www.kaggle.com/datasets/samiatisha/alzheimer-features-prediction'
            }
        }
    
    def setup_kaggle_api(self):
        """Setup Kaggle API authentication"""
        try:
            # Try to authenticate
            self.api.authenticate()
            print("✓ Kaggle API authenticated successfully!")
            return True
        except Exception as e:
            print("✗ Kaggle API authentication failed!")
            print("\nTo set up Kaggle API:")
            print("1. Go to https://www.kaggle.com/account")
            print("2. Click 'Create New API Token'")
            print("3. Download the kaggle.json file")
            print("4. Place it in ~/.kaggle/ directory")
            print("5. Set permissions: chmod 600 ~/.kaggle/kaggle.json")
            print(f"\nError: {str(e)}")
            return False
    
    def download_dataset(self, dataset_name):
        """Download a specific dataset from Kaggle"""
        if dataset_name not in self.datasets:
            print(f"✗ Dataset {dataset_name} not found in configuration")
            return None
        
        dataset_info = self.datasets[dataset_name]
        dataset_path = os.path.join(self.data_dir, dataset_name)
        
        print(f"\nDownloading {dataset_name}: {dataset_info['description']}")
        print(f"URL: {dataset_info['url']}")
        
        try:
            # Download dataset
            self.api.dataset_download_files(
                dataset_info['dataset'],
                path=dataset_path,
                unzip=True
            )
            print(f"✓ Successfully downloaded {dataset_name}")
            return dataset_path
        except Exception as e:
            print(f"✗ Error downloading {dataset_name}: {str(e)}")
            return None
    
    def download_all_datasets(self):
        """Download all configured datasets"""
        print("="*80)
        print("DOWNLOADING KAGGLE DATASETS FOR ALZHEIMER'S DISEASE CLASSIFICATION")
        print("="*80)
        
        # Setup API first
        if not self.setup_kaggle_api():
            return None
        
        downloaded_paths = {}
        
        for dataset_name in self.datasets.keys():
            path = self.download_dataset(dataset_name)
            if path:
                downloaded_paths[dataset_name] = path
        
        return downloaded_paths
    
    def inspect_datasets(self, downloaded_paths):
        """Inspect downloaded datasets"""
        print("\n" + "="*80)
        print("DATASET INSPECTION")
        print("="*80)
        
        all_datasets = {}
        
        for dataset_name, path in downloaded_paths.items():
            print(f"\n{'='*60}")
            print(f"INSPECTING: {dataset_name}")
            print(f"{'='*60}")
            
            # Find CSV files in the downloaded directory
            csv_files = []
            for root, dirs, files in os.walk(path):
                for file in files:
                    if file.endswith('.csv'):
                        csv_files.append(os.path.join(root, file))
            
            if not csv_files:
                print(f"No CSV files found in {dataset_name}")
                continue
            
            for csv_file in csv_files:
                print(f"\nFile: {os.path.basename(csv_file)}")
                print(f"Path: {csv_file}")
                
                try:
                    # Read and inspect the CSV file
                    df = pd.read_csv(csv_file)
                    print(f"Shape: {df.shape}")
                    print(f"Columns: {list(df.columns)}")
                    print(f"Data types:\n{df.dtypes}")
                    print(f"Missing values:\n{df.isnull().sum()}")
                    
                    # Check for clinical features
                    clinical_features = self.find_clinical_features(df)
                    print(f"Clinical features found: {clinical_features}")
                    
                    # Show first few rows
                    print(f"\nFirst 5 rows:")
                    print(df.head())
                    
                    # Store dataset info
                    all_datasets[f"{dataset_name}_{os.path.basename(csv_file)}"] = {
                        'dataframe': df,
                        'clinical_features': clinical_features,
                        'path': csv_file,
                        'dataset_name': dataset_name
                    }
                    
                except Exception as e:
                    print(f"Error reading {csv_file}: {str(e)}")
        
        return all_datasets
    
    def find_clinical_features(self, df):
        """Identify clinical features in the dataset"""
        clinical_features = {
            'MMSE': ['MMSE', 'mmse', 'Mini-Mental State Examination'],
            'CDR': ['CDR', 'cdr', 'Clinical Dementia Rating'],
            'Age': ['Age', 'age', 'AGE'],
            'Education': ['Education', 'education', 'EDUC', 'educ'],
            'SES': ['SES', 'ses', 'Socioeconomic Status'],
            'Gender': ['Gender', 'gender', 'M/F', 'Sex', 'sex'],
            'eTIV': ['eTIV', 'etiv', 'Estimated Total Intracranial Volume'],
            'nWBV': ['nWBV', 'nwbv', 'Normalized Whole Brain Volume'],
            'ASF': ['ASF', 'asf', 'Atlas Scaling Factor'],
            'Hand': ['Hand', 'hand', 'Handedness']
        }
        
        found_features = {}
        for feature_type, possible_names in clinical_features.items():
            for col in df.columns:
                if any(name.lower() in col.lower() for name in possible_names):
                    found_features[feature_type] = col
                    break
        
        return found_features
    
    def combine_datasets(self, all_datasets):
        """Combine all datasets into a unified format"""
        print("\n" + "="*80)
        print("COMBINING DATASETS")
        print("="*80)
        
        combined_dfs = []
        
        for dataset_key, dataset_info in all_datasets.items():
            df = dataset_info['dataframe']
            clinical_features = dataset_info['clinical_features']
            dataset_name = dataset_info['dataset_name']
            
            print(f"\nProcessing {dataset_key}:")
            print(f"  Shape: {df.shape}")
            print(f"  Clinical features: {clinical_features}")
            
            # Add dataset source column
            df['dataset_source'] = dataset_name
            
            # Standardize column names
            df_standardized = self.standardize_column_names(df)
            
            # Keep only relevant columns
            relevant_cols = ['mmse', 'cdr', 'age', 'education', 'ses', 'gender', 
                           'etiv', 'nwbv', 'asf', 'handedness', 'diagnosis', 'dataset_source']
            available_cols = [col for col in relevant_cols if col in df_standardized.columns]
            
            if len(available_cols) >= 3:  # At least 3 relevant columns
                df_filtered = df_standardized[available_cols].copy()
                combined_dfs.append(df_filtered)
                print(f"  ✓ Added {len(df_filtered)} samples from {dataset_name}")
            else:
                print(f"  ✗ Skipping {dataset_name} - insufficient clinical features")
        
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
            print("✗ No valid datasets found!")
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
            'Class': 'diagnosis',
            'Converted': 'diagnosis',
            'Stable': 'diagnosis'
        }
        
        df_standardized = df.copy()
        for old_name, new_name in column_mapping.items():
            if old_name in df_standardized.columns:
                df_standardized = df_standardized.rename(columns={old_name: new_name})
        
        return df_standardized

def main():
    """Main function to download and process datasets"""
    downloader = KaggleDatasetDownloader()
    
    # Download all datasets
    downloaded_paths = downloader.download_all_datasets()
    
    if not downloaded_paths:
        print("No datasets downloaded successfully!")
        return None
    
    # Inspect datasets
    all_datasets = downloader.inspect_datasets(downloaded_paths)
    
    if not all_datasets:
        print("No valid datasets found!")
        return None
    
    # Combine datasets
    combined_data = downloader.combine_datasets(all_datasets)
    
    if combined_data is not None:
        print("\n" + "="*80)
        print("DATASET DOWNLOAD AND COMBINATION COMPLETED SUCCESSFULLY!")
        print("="*80)
        print(f"Combined dataset saved to: data/combined_alzheimer_datasets.csv")
        print(f"Total samples: {len(combined_data)}")
        print(f"Features: {list(combined_data.columns)}")
        
        return combined_data
    else:
        print("Failed to combine datasets!")
        return None

if __name__ == "__main__":
    combined_data = main()
