# Sensor Anomaly Detection

## Overview

This project implements a comprehensive machine learning pipeline for detecting anomalies in industrial sensor data. The goal is to identify abnormal sensor readings that indicate equipment malfunction or data corruption, enabling proactive maintenance and system reliability.

**Dataset**: ~1.6M sensor readings with 5 sensor features (X1-X5) and highly imbalanced target (0.86% anomalies, 99.14% normal).

---

## Problem Statement

- **Class Imbalance**: Only 0.86% of readings are anomalies (Class 1), 99.14% are normal (Class 0)
- **Data Quality**: Extreme outliers in X3 and X4 (values up to 10³⁸) indicating sensor malfunction
- **Complex Patterns**: Anomalies result from non-linear interactions between multiple sensors
- **Objective**: Build a model with high recall (detect most anomalies) while maintaining reasonable precision

---

## Data Preprocessing

### 1. Outlier Handling
- Identified extreme values using boxplot analysis and percentile statistics
- Applied percentile-based capping (1st–99th percentile) to remove erroneous spikes
- Preserved realistic sensor variation while preventing distortion during training

### 2. Missing Values
- Verified no missing data across all features

### 3. Feature Engineering

#### Time-Based Features
- `dayofweek`: Day of week (0-6)
- `month`: Month (1-12)
- `day`: Day of month

#### Sensor Statistical Features
- `sensor_mean` : Average across all 5 sensors
- `sensor_std`: Standard deviation
- `sensor_max`, `sensor_min` : Maximum and minimum readings
-  `sensor_range`: Difference between max and min

#### Sensor Interaction Features
- `X1_X2_ratio`: Ratio between two sensors
- `X3_X4_diff`: Difference indicating sensor disagreement
- `X5_X1_product`: Product interaction feature

#### Rolling Time-Series Features (window=5)
- `{X}_roll_mean`: Rolling mean for each sensor
- `{X}_roll_std`: Rolling standard deviation

#### Rate of Change Features
- `{X}_diff`: Difference from previous timestamp (detects sudden jumps)

### 4. Feature Selection
- Removed highly correlated features (correlation > 0.95)
- Reduced redundancy while preserving meaningful relationships

---

## Models Tested

### Classical Models: 
1. **Logistic Regression**
     - High recall (0.96) but low precision (0.12)
     - Linear boundary insufficient for complex patterns
3. **Support Vector Machine (Linear SVC)**
     - Similar performance to logistic regression
     - Efficient for large datasets
5. **Decision Tree**
     - Improved precision over linear models
     - Non-linear decision boundaries better capture relationships

### Advanced Models
4. **Random Forest**
    - Further improved F1-score through ensemble averaging
    - Reduced false positives effectively
6. **LightGBM** ⭐ **BEST MODEL**
   - Highest F1-score among all models
   - Gradient boosting captures complex feature interactions
   - Efficient on large-scale tabular data

7. **Neural Network (MLP)**
   - Architecture: 128 → 64 → 32 → 1 (with BatchNorm & Dropout)
   - Highest recall but lower precision than LightGBM

---

## Model Performance (Validation Set)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | - | 0.12 | 0.96 | - |
| Linear SVM | - | 0.12 | 0.96 | - |
| Decision Tree | - | ↑ | ↑ | ↑ |
| Random Forest | - | ↑↑ | ↑ | ↑↑ |
| **LightGBM** | **0.9969** | **0.38** | **0.88** | **0.53** |
| Neural Network | - | Lower | Highest | Lower |

---
**Key Insight** : LightGBM achieved the best balance between precision and recall (F1-score = 0.53).

## Handling Class Imbalance

1. **Stratified Train-Test Split**: Preserved class distribution
2. **Balanced Class Weights**: Applied via `class_weight='balanced'` or `scale_pos_weight`
3. **F1-Score as Primary Metric**: Better than accuracy for imbalanced data
4. **High Recall Priority**: Anomalies should not be missed

---

## Evaluation Metrics

### Confusion Matrix
- TP vs FP vs FN vs TN breakdown
- Visualized using seaborn heatmap

### Precision-Recall Curve
- PR-AUC computed to evaluate trade-offs
- Useful for imbalanced classification

### Cross-Validation
- Stratified 5-fold cross-validation
- Mean F1-score: 0.380 (stable across folds)
- Demonstrates good generalization

### Error Analysis
- Identified false positives (normal incorrectly flagged)
- Identified false negatives (missed anomalies)
- Analyzed feature patterns in misclassified samples

---

## Dependencies

```bash
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn tensorflow pyarrow
```

- **Data Processing**: pandas, numpy, pyarrow
- **Machine Learning**: scikit-learn, lightgbm
- **Deep Learning**: tensorflow/keras
- **Visualization**: matplotlib, seaborn

---

## Files & Structure

| File | Description |
|------|-------------|
| `train.parquet` | Training dataset (~1.6M samples) |
| `test.parquet` | Test dataset |
| `Sensor Anomaly Dection.ipynb` | Complete notebook with analysis |

---

## Key Findings

1. **Feature Engineering is Critical**: Temporal and interaction features captured complex patterns
2. **Non-linear Models Outperform Linear**: Gradient boosting (LightGBM) best for tabular anomaly detection
3. **Class Imbalance Handling Matters**: Proper weighting and metrics essential for rare-event detection
4. **Ensemble Methods Win**: Averaging multiple models reduces false positives
5. **Cross-Validation Validates Robustness**: Stable F1-scores across folds indicate good generalization

---



## Future Improvements

- Hyperparameter tuning (GridSearchCV/Bayesian Optimization)
- Ensemble with multiple models (voting/stacking)
- Autoencoders for unsupervised anomaly detection
- Real-time inference optimization
- Feature importance analysis for interpretability
- Handling temporal dependencies with LSTM/GRU

---

## Author

Vinay Ratnakar
