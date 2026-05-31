"""
Predictive Analytics — Employee Attrition Prediction
======================================================
Author  : Mustafa Abdelaziz
Goal    : Predict whether an employee will leave the company (attrition)
Models  : Random Forest  +  Gradient Boosting (XGBoost-style)
Dataset : Synthetic HR dataset (generated for demonstration)
"""

# ─────────────────────────────────────────
# STEP 1: Import Libraries
# ─────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# STEP 2: Generate Synthetic HR Dataset
# ─────────────────────────────────────────
np.random.seed(42)
n = 1000

def generate_hr_data(n):
    """Generate a realistic HR attrition dataset."""
    age          = np.random.randint(22, 60, n)
    salary       = np.random.randint(30000, 120000, n)
    years_at_co  = np.random.randint(0, 20, n)
    satisfaction = np.random.choice([1, 2, 3, 4, 5], n, p=[0.1, 0.15, 0.3, 0.3, 0.15])
    overtime     = np.random.choice([0, 1], n, p=[0.7, 0.3])
    distance     = np.random.randint(1, 30, n)
    department   = np.random.choice(['Sales', 'IT', 'HR', 'Finance', 'R&D'], n)
    num_projects = np.random.randint(1, 8, n)

    # Attrition logic — employees more likely to leave if:
    # low satisfaction, overtime, low salary, many projects
    attrition_prob = (
        (5 - satisfaction) * 0.08 +
        overtime * 0.15 +
        (salary < 50000) * 0.12 +
        (num_projects > 5) * 0.10 +
        (years_at_co < 2) * 0.10 +
        np.random.uniform(0, 0.1, n)
    )
    attrition = (attrition_prob > 0.4).astype(int)

    return pd.DataFrame({
        'Age': age,
        'Salary': salary,
        'YearsAtCompany': years_at_co,
        'JobSatisfaction': satisfaction,
        'OverTime': overtime,
        'DistanceFromHome': distance,
        'Department': department,
        'NumProjects': num_projects,
        'Attrition': attrition
    })

df = generate_hr_data(n)
df.to_csv('hr_data.csv', index=False)
print("=" * 55)
print("  STEP 2 — Dataset Generated & Saved")
print("=" * 55)
print(f"  Total rows  : {len(df)}")
print(f"  Attrition=1 : {df['Attrition'].sum()} ({df['Attrition'].mean()*100:.1f}%)")
print(f"  Attrition=0 : {(df['Attrition']==0).sum()}")
print()

# ─────────────────────────────────────────
# STEP 3: Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────
print("=" * 55)
print("  STEP 3 — EDA")
print("=" * 55)
print(df.describe().round(2).to_string())
print(f"\n  Missing values:\n{df.isnull().sum()}")
print()

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle('HR Attrition — EDA', fontsize=14, fontweight='bold')

# Distribution of Attrition
axes[0, 0].bar(['Stay', 'Leave'],
                df['Attrition'].value_counts().values,
                color=['#4CAF50', '#F44336'])
axes[0, 0].set_title('Attrition Distribution')
axes[0, 0].set_ylabel('Count')

# Salary vs Attrition
df.boxplot(column='Salary', by='Attrition', ax=axes[0, 1])
axes[0, 1].set_title('Salary by Attrition')
axes[0, 1].set_xlabel('Attrition (0=Stay, 1=Leave)')
plt.sca(axes[0, 1])
plt.title('Salary by Attrition')

# Satisfaction vs Attrition
sat_att = df.groupby('JobSatisfaction')['Attrition'].mean() * 100
axes[0, 2].bar(sat_att.index, sat_att.values, color='#2196F3')
axes[0, 2].set_title('Attrition Rate by Satisfaction')
axes[0, 2].set_xlabel('Job Satisfaction (1=Low, 5=High)')
axes[0, 2].set_ylabel('Attrition Rate (%)')

# Department vs Attrition
dept_att = df.groupby('Department')['Attrition'].mean() * 100
axes[1, 0].barh(dept_att.index, dept_att.values, color='#9C27B0')
axes[1, 0].set_title('Attrition Rate by Department')
axes[1, 0].set_xlabel('Attrition Rate (%)')

# OverTime vs Attrition
ot_att = df.groupby('OverTime')['Attrition'].mean() * 100
axes[1, 1].bar(['No Overtime', 'Overtime'], ot_att.values, color=['#00BCD4', '#FF5722'])
axes[1, 1].set_title('Attrition Rate — Overtime')
axes[1, 1].set_ylabel('Attrition Rate (%)')

# Age Distribution
axes[1, 2].hist(df[df['Attrition']==0]['Age'], alpha=0.6, label='Stay', color='#4CAF50', bins=20)
axes[1, 2].hist(df[df['Attrition']==1]['Age'], alpha=0.6, label='Leave', color='#F44336', bins=20)
axes[1, 2].set_title('Age Distribution')
axes[1, 2].legend()

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=120, bbox_inches='tight')
plt.close()
print("  EDA plots saved → eda_plots.png")

# ─────────────────────────────────────────
# STEP 4: Feature Engineering & Preprocessing
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 4 — Feature Engineering")
print("=" * 55)

# Encode categorical column
le = LabelEncoder()
df['Department_encoded'] = le.fit_transform(df['Department'])

# New feature: salary per year at company
df['SalaryPerYear'] = df['Salary'] / (df['YearsAtCompany'] + 1)

features = [
    'Age', 'Salary', 'YearsAtCompany', 'JobSatisfaction',
    'OverTime', 'DistanceFromHome', 'NumProjects',
    'Department_encoded', 'SalaryPerYear'
]

X = df[features]
y = df['Attrition']

print(f"  Features used : {features}")
print(f"  X shape       : {X.shape}")
print(f"  y shape       : {y.shape}")

# ─────────────────────────────────────────
# STEP 5: Train / Test Split
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train size : {len(X_train)} rows")
print(f"  Test size  : {len(X_test)} rows")

# ─────────────────────────────────────────
# STEP 6: Train Random Forest
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 6 — Training Random Forest")
print("=" * 55)

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_pred  = rf_model.predict(X_test)
rf_proba = rf_model.predict_proba(X_test)[:, 1]
rf_acc   = accuracy_score(y_test, rf_pred)
rf_auc   = roc_auc_score(y_test, rf_proba)

print(f"  Accuracy : {rf_acc:.4f}  ({rf_acc*100:.2f}%)")
print(f"  ROC-AUC  : {rf_auc:.4f}")
print(f"\n  Classification Report:\n{classification_report(y_test, rf_pred)}")

# ─────────────────────────────────────────
# STEP 7: Cross-Validation
# ─────────────────────────────────────────
print("=" * 55)
print("  STEP 7 — Cross-Validation (5-Fold)")
print("=" * 55)

cv_scores = cross_val_score(rf_model, X, y, cv=5, scoring='accuracy')
print(f"  CV Scores  : {[round(s, 4) for s in cv_scores]}")
print(f"  CV Mean    : {cv_scores.mean():.4f}")
print(f"  CV Std     : {cv_scores.std():.4f}")

# ─────────────────────────────────────────
# STEP 8: Gradient Boosting (XGBoost alternative)
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 8 — Gradient Boosting (XGBoost-style)")
print("=" * 55)

gb_model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    random_state=42
)
gb_model.fit(X_train, y_train)
gb_pred  = gb_model.predict(X_test)
gb_proba = gb_model.predict_proba(X_test)[:, 1]
gb_acc   = accuracy_score(y_test, gb_pred)
gb_auc   = roc_auc_score(y_test, gb_proba)

print(f"  Accuracy : {gb_acc:.4f}  ({gb_acc*100:.2f}%)")
print(f"  ROC-AUC  : {gb_auc:.4f}")
print(f"\n  Classification Report:\n{classification_report(y_test, gb_pred)}")

# ─────────────────────────────────────────
# STEP 9: Visualise Results
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Model Results', fontsize=14, fontweight='bold')

# Confusion Matrix — Random Forest
cm_rf = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm_rf, annot=True, fmt='d', ax=axes[0],
            cmap='Blues', xticklabels=['Stay','Leave'],
            yticklabels=['Stay','Leave'])
axes[0].set_title(f'Random Forest\nAccuracy: {rf_acc*100:.1f}%')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# Confusion Matrix — Gradient Boosting
cm_gb = confusion_matrix(y_test, gb_pred)
sns.heatmap(cm_gb, annot=True, fmt='d', ax=axes[1],
            cmap='Greens', xticklabels=['Stay','Leave'],
            yticklabels=['Stay','Leave'])
axes[1].set_title(f'Gradient Boosting\nAccuracy: {gb_acc*100:.1f}%')
axes[1].set_ylabel('Actual')
axes[1].set_xlabel('Predicted')

# Feature Importance
importances = pd.Series(rf_model.feature_importances_, index=features)
importances.sort_values().plot(kind='barh', ax=axes[2], color='#3F51B5')
axes[2].set_title('Feature Importance (Random Forest)')
axes[2].set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig('model_results.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n  Result plots saved → model_results.png")

# ─────────────────────────────────────────
# STEP 10: ROC Curve
# ─────────────────────────────────────────
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)
fpr_gb, tpr_gb, _ = roc_curve(y_test, gb_proba)

plt.figure(figsize=(7, 5))
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={rf_auc:.3f})', color='#2196F3')
plt.plot(fpr_gb, tpr_gb, label=f'Gradient Boosting (AUC={gb_auc:.3f})', color='#4CAF50')
plt.plot([0, 1], [0, 1], 'k--', label='Random Baseline')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=120, bbox_inches='tight')
plt.close()
print("  ROC curve saved  → roc_curve.png")

# ─────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("  FINAL SUMMARY")
print("=" * 55)
print(f"  {'Model':<25} {'Accuracy':>10} {'AUC':>10}")
print(f"  {'-'*45}")
print(f"  {'Random Forest':<25} {rf_acc*100:>9.2f}% {rf_auc:>10.4f}")
print(f"  {'Gradient Boosting':<25} {gb_acc*100:>9.2f}% {gb_auc:>10.4f}")
print("=" * 55)
print("\n  Files generated:")
print("    hr_data.csv       — raw dataset")
print("    eda_plots.png     — exploratory analysis charts")
print("    model_results.png — confusion matrices + feature importance")
print("    roc_curve.png     — ROC curves comparison")
print("\n  Done!")
