# Alzheimer's Disease Classification using ANFIS

This project implements a comprehensive neuro-fuzzy system for Alzheimer's disease classification using clinical features. The system uses ANFIS (Adaptive Neuro-Fuzzy Inference System) to create interpretable models that can help in early detection and diagnosis.

## Features

- **Multi-dataset Integration**: Combines 4 different Kaggle datasets with clinical features
- **Advanced Preprocessing**: Handles missing values, normalization, and class imbalance
- **ANFIS Implementation**: Custom neuro-fuzzy model with interpretable rules
- **Baseline Comparison**: Compares with traditional ML models (SVM, Random Forest, etc.)
- **Rule Extraction**: Generates human-readable fuzzy rules for clinical interpretation

## Clinical Features Used

- **MMSE** (Mini-Mental State Examination)
- **CDR** (Clinical Dementia Rating)
- **Age**
- **Education Level**
- **SES** (Socioeconomic Status)
- **Gender**
- **eTIV** (Estimated Total Intracranial Volume)
- **nWBV** (Normalized Whole Brain Volume)

## Datasets

1. **Alzheimer's Disease Dataset by Rabie El Kharoua** - 2,149 patients with comprehensive clinical features
2. **Alzheimer Features by brsdincer** - Clinical and cognitive test results
3. **MRI and Alzheimers (OASIS Cross-sectional) by jboysen** - Widely used dataset with clinical features
4. **Alzheimer Features Prediction by sami atisha** - Clean dataset for prototyping

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Set up Kaggle API:
   - Download your Kaggle API key from https://www.kaggle.com/account
   - Place `kaggle.json` in `~/.kaggle/` directory

## Usage

### Quick Start
```python
from main_pipeline import AlzheimerClassificationPipeline

# Create and run the complete pipeline
pipeline = AlzheimerClassificationPipeline()
pipeline.run_complete_pipeline()
```

### Step-by-Step Usage
```python
# Initialize pipeline
pipeline = AlzheimerClassificationPipeline()

# Step 1: Download and combine datasets
pipeline.download_and_combine_datasets()

# Step 2: Preprocess data
pipeline.preprocess_data()

# Step 3: Train ANFIS model
pipeline.train_anfis_model()

# Step 4: Train baseline models
pipeline.train_baseline_models()

# Step 5: Evaluate models
pipeline.evaluate_models()

# Step 6: Extract and interpret rules
pipeline.extract_and_interpret_rules()

# Step 7: Generate report
pipeline.generate_report()
```

## Project Structure

```
sc/
├── data_downloader.py      # Downloads and combines Kaggle datasets
├── data_preprocessor.py    # Data preprocessing pipeline
├── anfis_model.py         # ANFIS implementation and baseline models
├── main_pipeline.py       # Main pipeline orchestrator
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── data/                 # Downloaded datasets (created automatically)
└── results/              # Results and reports (created automatically)
```

## Key Components

### 1. Data Downloader (`data_downloader.py`)
- Downloads datasets from Kaggle
- Standardizes column names across datasets
- Combines multiple datasets into a unified format
- Identifies clinical features automatically

### 2. Data Preprocessor (`data_preprocessor.py`)
- Handles missing values using KNN imputation
- Normalizes features using StandardScaler
- Addresses class imbalance with SMOTE
- Performs feature selection using mutual information
- Splits data into training/testing sets

### 3. ANFIS Model (`anfis_model.py`)
- Implements fuzzy sets with triangular membership functions
- Generates fuzzy rules based on data patterns
- Uses neural network training for parameter optimization
- Provides interpretable rule extraction
- Includes baseline model comparison

### 4. Main Pipeline (`main_pipeline.py`)
- Orchestrates the complete workflow
- Generates comprehensive reports
- Creates visualizations and comparisons
- Saves results for further analysis

## Model Interpretability

The ANFIS model generates human-readable fuzzy rules such as:

```
Rule 1: IF Feature_0 is Low_0 AND Feature_1 is High_1 THEN Class = AD (Weight: 0.850)
Rule 2: IF Feature_0 is Medium_0 AND Feature_2 is Low_2 THEN Class = MCI (Weight: 0.720)
```

These rules can be interpreted clinically:
- "IF MMSE is low AND age is high THEN AD risk is high"
- "IF MMSE is moderate AND education is low THEN MCI risk is high"

## Results

The pipeline generates:
- Model performance comparisons
- Confusion matrices
- Feature importance analysis
- Fuzzy rule extraction
- Comprehensive analysis report
- Visualization plots

## Requirements

- Python 3.8+
- Kaggle API key
- Internet connection for dataset download

## Dependencies

- pandas
- numpy
- scikit-learn
- imbalanced-learn
- matplotlib
- seaborn
- plotly
- anfis
- xanfis
- kaggle

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is for educational and research purposes. Please ensure you comply with the terms of use for the Kaggle datasets.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{alzheimer_anfis,
  title={Alzheimer's Disease Classification using ANFIS},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/alzheimer-anfis}
}
```

## Contact

For questions or issues, please open an issue on GitHub or contact [your-email@domain.com].
