# High Accuracy Alzheimer's Disease Classification Report
## Using Advanced ANFIS (Target: 0.8890 accuracy)

## Dataset Information
- Total samples: 2766
- Features: ['mmse', 'cdr', 'age', 'education', 'ses', 'gender', 'etiv', 'nwbv', 'asf', 'handedness', 'diagnosis', 'dataset_source']
- Classes: {'MCI': 1105, 'Nondemented': 818, 'Demented': 612, 'AD': 162, 'Normal': 69}
- Dataset sources: {'rabie': 2000, 'oasis': 416, 'samiatisha': 200, 'alzheimer_features': 150}

## Model Performance
- Advanced ANFIS Accuracy: 0.4268
- Advanced ANFIS F1-Score (Macro): 0.3498
- Advanced ANFIS F1-Score (Weighted): 0.3498
- Target Accuracy: 0.8890
- ❌ Target not reached (gap: 0.4622)

## Fuzzy Rules
1. Rule 1: IF Feature_2 is Medium_Low_2 AND Feature_8 is Very_High_8 AND Feature_4 is Medium_Low_4 THEN Class = MCI (Weight: 1.000, Confidence: 0.667)
2. Rule 2: IF Feature_3 is Medium_3 AND Feature_13 is Medium_13 AND Feature_4 is Medium_4 THEN Class = Normal (Weight: 1.000, Confidence: 0.667)
