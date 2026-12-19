"""
Data Downloader for Alzheimer's Disease Datasets
Downloads and combines multiple Kaggle datasets for neuro-fuzzy modeling
"""

import os
import pandas as pd
import numpy as np
from kaggle.api.kaggle_api_extended import KaggleApi
import zipfile
import warnings
warnings.filterwarnings('ignore')

class AlzheimerDataDownloader:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.api = KaggleApi()
        self.api.authenticate()
        
        # Create data directory if it doesn't exist
        os.makedirs(data_dir, exist_ok=True)
        
        # Dataset configurations
        self.datasets = {
            'rabie_elkharoua': {
                'dataset': 'rabieelkharoua/alzheimer-disease-dataset',
                'files': ['oasis_longitudinal.csv'],
                'description': 'Comprehensive clinical features with 2,149 patients'
            },
            'brsdincer': {
                'dataset': 'brsdincer/alzheimer-features',
                'files': ['alzheimer.csv'],
                'description': 'Clinical and cognitive test results'
            },
            'jboysen_oasis': {
                'dataset': 'jboysen/mri-and-alzheimers',
                'files': ['oasis_cross-sectional.csv'],
                'description': 'OASIS cross-sectional with clinical features'
            },
            'samiatisha': {
                'dataset': 'samiatisha/alzheimer-features-prediction',
                'files': ['alzheimer.csv'],
                'description': 'Clean dataset for prototyping'
            }
        }
    
    def download_dataset(self, dataset_name):
        """Download a specific dataset from Kaggle"""
        if dataset_name not in self.datasets:
            raise ValueError(f"Dataset {dataset_name} not found")
        
        dataset_info = self.datasets[dataset_name]
        dataset_path = os.path.join(self.data_dir, dataset_name)
        
        print(f"Downloading {dataset_name}: {dataset_info['description']}")
        
        try:
            # Download dataset
            self.api.dataset_download_files(
                dataset_info['dataset'],
                path=dataset_path,
                unzip=True
            )
            print(f"Successfully downloaded {dataset_name}")
            return dataset_path
        except Exception as e:
            print(f"Error downloading {dataset_name}: {str(e)}")
            return None
    
    def download_all_datasets(self):
        """Download all configured datasets"""
        downloaded_paths = {}
        
        for dataset_name in self.datasets.keys():
            path = self.download_dataset(dataset_name)
            if path:
                downloaded_paths[dataset_name] = path
        
        return downloaded_paths
    
    def inspect_dataset(self, file_path):
        """Inspect a dataset file to understand its structure"""
        try:
            df = pd.read_csv(file_path)
            print(f"\nDataset: {file_path}")
            print(f"Shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            print(f"Missing values:\n{df.isnull().sum()}")
            print(f"Data types:\n{df.dtypes}")
            print(f"First few rows:\n{df.head()}")
            return df
        except Exception as e:
            print(f"Error reading {file_path}: {str(e)}")
            return None
    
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
            'nWBV': ['nWBV', 'nwbv', 'Normalized Whole Brain Volume']
        }
        
        found_features = {}
        for feature_type, possible_names in clinical_features.items():
            for col in df.columns:
                if any(name.lower() in col.lower() for name in possible_names):
                    found_features[feature_type] = col
                    break
        
        return found_features

def main():
    """Main function to download and inspect datasets"""
    downloader = AlzheimerDataDownloader()
    
    print("Downloading Alzheimer's Disease datasets...")
    downloaded_paths = downloader.download_all_datasets()
    
    print("\n" + "="*50)
    print("DATASET INSPECTION")
    print("="*50)
    
    all_datasets = {}
    
    for dataset_name, path in downloaded_paths.items():
        print(f"\nProcessing {dataset_name}...")
        
        # Find CSV files in the downloaded directory
        csv_files = []
        for root, dirs, files in os.walk(path):
            for file in files:
                if file.endswith('.csv'):
                    csv_files.append(os.path.join(root, file))
        
        for csv_file in csv_files:
            df = downloader.inspect_dataset(csv_file)
            if df is not None:
                clinical_features = downloader.find_clinical_features(df)
                print(f"Clinical features found: {clinical_features}")
                all_datasets[f"{dataset_name}_{os.path.basename(csv_file)}"] = {
                    'dataframe': df,
                    'clinical_features': clinical_features,
                    'path': csv_file
                }
    
    return all_datasets

if __name__ == "__main__":
    datasets = main()
