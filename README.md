# 🔍 Predictive Analytics — Employee Attrition

[![CI](https://github.com/Mustafa-AbdElAziz-Mohamed/erp_ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Mustafa-AbdElAziz-Mohamed/erp_ai/actions/workflows/ci.yml)

## What This Project Does
Predicts whether an employee is likely to leave the company using machine learning.  
Two models are compared: **Random Forest** and **Gradient Boosting (XGBoost-style)**.

## Dataset
Synthetic HR dataset with 1,000 employee records and 9 features:

| Feature | Description |
|---|---|
| Age | Employee age |
| Salary | Annual salary (USD) |
| YearsAtCompany | Tenure in years |
| JobSatisfaction | Rating 1–5 |
| OverTime | Works overtime (0/1) |
| DistanceFromHome | Commute distance (km) |
| NumProjects | Active projects |
| Department | Sales / IT / HR / Finance / R&D |
| Attrition | **Target**: 0 = Stay, 1 = Leave |

## ML Pipeline

```
Raw Data → EDA → Feature Engineering → Train/Test Split
       → Random Forest → Evaluation
       → Gradient Boosting → Evaluation
       → ROC Curve Comparison → Report
```

## How to Run

```bash
pip install -r requirements.txt
python predict.py
```

## Output Files
- `hr_data.csv` — generated dataset
- `eda_plots.png` — exploratory analysis charts
- `model_results.png` — confusion matrices + feature importance
- `roc_curve.png` — ROC curve comparison

## Key Concepts Used
- **Random Forest**: ensemble of 200 decision trees, majority vote
- **Gradient Boosting**: sequential trees, each corrects previous errors
- **Cross-Validation**: 5-fold CV for reliable accuracy estimate
- **ROC-AUC**: measures model's ability to rank positives above negatives
- **Feature Importance**: which features matter most for the prediction

## Results

> **Data disclosure:** the dataset is synthetic and the attrition labels are generated from a hand-written formula over the same features the models train on, so these metrics largely measure re-learning that formula — they are a pipeline demonstration, not evidence of real-world predictive performance. Gradient Boosting here is scikit-learn's `GradientBoostingClassifier`, not XGBoost.

| Model | Accuracy | AUC |
|---|---|---|
| Random Forest | ~85% | ~0.90 |
| Gradient Boosting | ~86% | ~0.91 |

## Author
Mustafa Abdelaziz — AI & Data Engineer  
GitHub: https://github.com/Mustafa-AbdElAziz-Mohamed
