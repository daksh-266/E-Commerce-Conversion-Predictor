# Engage2Value: From Clicks to Conversions

Predicting purchase value from multi-session digital behavior using machine learning.

## Overview

**Engage2Value** is a machine learning project built for a conversion-value prediction task. The goal is to estimate a user's **purchaseValue** from anonymized session-level digital behavior across multiple touchpoints.

The dataset includes behavioral, device, traffic-source, and geographic features such as:

- session engagement metrics like `totalHits`, `pageViews`, and `totals.bounces`
- device and browser information like `deviceType`, `os`, and `browser`
- marketing attribution fields like `trafficSource.medium`, `trafficSource.campaign`, and `gclIdPresent`
- geographic descriptors like `geoNetwork.city`, `geoNetwork.region`, and `geoNetwork.continent`

This project focuses on transforming raw clickstream data into model-ready features and building predictive models that can estimate purchase potential accurately.

## Problem Statement

Given historical digital interaction data, predict the **purchaseValue** for each session in the test set.

This is a **regression** problem, and the competition is evaluated using:

- **Metric:** `r2_score()`

## Project Goals

- Predict purchase value from behavioral and attribution data
- Identify which session features are most useful for conversion-value prediction
- Build a reproducible preprocessing and modeling workflow
- Compare multiple machine learning approaches
- Create a competition-ready submission file

## Key Highlights

- Exploratory analysis on user engagement and geography-based patterns
- Data cleaning and missing-value handling
- Custom categorical encoding for high-cardinality features
- Feature scaling for numeric variables
- Model comparison across tree-based and linear baselines
- Hyperparameter tuning using cross-validation
- Ensemble experimentation for stronger generalization
- End-to-end pipeline for training and prediction

## Repository Workflow

### 1. Data Loading
The train and test datasets are loaded and inspected for:
- data types
- missing values
- unique category counts
- basic sanity checks

### 2. Exploratory Data Analysis
The notebook explores relationships such as:
- page views vs. purchase value
- device type vs. engagement behavior
- continental and regional differences in traffic patterns

### 3. Data Cleaning
Common preprocessing steps include:
- filling missing values
- dropping low-information columns
- reducing noisy categorical levels
- checking for constant or near-constant features

### 4. Feature Engineering
The project includes feature preparation for both numerical and categorical inputs:
- numerical imputation and scaling
- categorical encoding for high-cardinality columns
- custom encoding strategies for rare categories
- train/test-consistent transformations

### 5. Model Development
Several models were explored, including:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- MLP Classifier
- Ridge Regression as a baseline regression model

### 6. Hyperparameter Tuning
Cross-validated tuning was used to improve performance, especially for boosting-based models. The workflow includes:
- `GridSearchCV`
- `RandomizedSearchCV`
- `StratifiedKFold` / cross-validation setup
- class balancing strategies for classification-style experiments

### 7. Prediction & Submission
Final predictions are generated for the test set and saved in competition format with:
- `id`
- `purchaseValue`

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- XGBoost

## File Structure

```text
├── README.md
├── notebook.ipynb
├── train_data.csv
└── test_data.csv
```

## How to Run

1. Place the dataset files in the working directory.
2. Open the notebook and run the cells in order.
3. Train the model using the preprocessing and tuning pipeline.
4. Generate predictions for the test set.
5. Export the final submission file.

## Future Improvements

- Use stronger regression objectives directly aligned with the competition metric
- Add target encoding or CatBoost-style handling for categorical variables
- Explore log-transforming the target for skewed purchase values
- Build a unified regression pipeline with optimized feature selection
- Test stacking or blending for improved leaderboard performance

## Project Summary

Engage2Value is a practical machine learning project that combines exploratory data analysis, feature engineering, preprocessing, model comparison, and hyperparameter tuning to predict purchase value from digital behavior data. It is a solid example of working with real-world tabular data and building a full competition workflow.

