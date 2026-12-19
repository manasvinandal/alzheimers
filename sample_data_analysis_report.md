# Alzheimer's Disease Classification Report
## Using Improved ANFIS (Adaptive Neuro-Fuzzy Inference System)
## Sample Dataset Analysis

## Dataset Information
- Total samples: 2766
- Features: ['mmse', 'cdr', 'age', 'education', 'ses', 'gender', 'etiv', 'nwbv', 'asf', 'handedness', 'diagnosis', 'dataset_source']
- Classes: {'MCI': 1105, 'Nondemented': 818, 'Demented': 612, 'AD': 162, 'Normal': 69}
- Dataset sources: {'rabie': 2000, 'oasis': 416, 'samiatisha': 200, 'alzheimer_features': 150}

## Model Performance
- Improved ANFIS Accuracy: 0.5548
- Improved ANFIS F1-Score (Macro): 0.5490
- Improved ANFIS F1-Score (Weighted): 0.5490

## Fuzzy Rules
1. Rule 1: IF Feature_6 is Medium_6 AND Feature_3 is Medium_3 AND Feature_0 is Medium_0 THEN Class = AD (Weight: 1.024, Confidence: 0.670)
2. Rule 2: IF Feature_6 is Medium_6 AND Feature_0 is Medium_0 AND Feature_5 is Medium_5 THEN Class = AD (Weight: 1.024, Confidence: 0.670)
3. Rule 3: IF Feature_6 is Medium_6 AND Feature_0 is Medium_0 AND Feature_4 is Medium_4 THEN Class = AD (Weight: 1.024, Confidence: 0.670)
4. Rule 4: IF Feature_3 is Medium_3 AND Feature_6 is Medium_6 AND Feature_1 is Medium_1 THEN Class = AD (Weight: 1.024, Confidence: 0.670)
5. Rule 5: IF Feature_6 is Medium_6 AND Feature_7 is Very_Low_7 AND Feature_5 is Medium_5 THEN Class = AD (Weight: 1.024, Confidence: 0.670)
6. Rule 6: IF Feature_6 is Medium_6 AND Feature_3 is Medium_3 AND Feature_1 is Medium_1 THEN Class = AD (Weight: 1.024, Confidence: 0.670)
7. Rule 7: IF Feature_3 is Medium_3 AND Feature_6 is Medium_6 AND Feature_0 is Medium_0 THEN Class = AD (Weight: 1.024, Confidence: 0.670)
8. Rule 8: IF Feature_6 is Medium_6 AND Feature_3 is Medium_3 AND Feature_2 is Medium_2 THEN Class = AD (Weight: 1.024, Confidence: 0.670)
9. Rule 9: IF Feature_0 is Medium_0 AND Feature_6 is Medium_6 AND Feature_3 is Medium_3 THEN Class = AD (Weight: 1.024, Confidence: 0.670)
10. Rule 10: IF Feature_3 is Medium_3 AND Feature_6 is Medium_6 AND Feature_4 is Medium_4 THEN Class = AD (Weight: 1.024, Confidence: 0.670)
11. Rule 11: IF Feature_4 is High_4 AND Feature_6 is Medium_6 AND Feature_3 is Medium_3 THEN Class = MCI (Weight: 1.023, Confidence: 0.669)
12. Rule 12: IF Feature_6 is Medium_6 AND Feature_3 is Medium_3 AND Feature_2 is Medium_2 THEN Class = MCI (Weight: 1.023, Confidence: 0.669)
13. Rule 13: IF Feature_7 is Very_High_7 AND Feature_4 is High_4 AND Feature_0 is Medium_0 THEN Class = MCI (Weight: 1.023, Confidence: 0.669)
14. Rule 14: IF Feature_6 is Medium_6 AND Feature_3 is Medium_3 AND Feature_7 is Very_High_7 THEN Class = MCI (Weight: 1.023, Confidence: 0.669)
15. Rule 15: IF Feature_3 is Medium_3 AND Feature_6 is Medium_6 AND Feature_2 is Medium_2 THEN Class = MCI (Weight: 1.023, Confidence: 0.669)
