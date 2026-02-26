# 📊 ML Model Comparison Dashboard — Product Requirements Document

**Project Name:** ML Model Comparison Dashboard  
**Version:** 1.0  
**Status:** Ready to Build  
**Stack:** Python · scikit-learn · Streamlit · Pandas · Plotly  
**Cost:** $0 — Fully Free & Open Source

---

## 1. Overview

A local web dashboard that trains multiple ML models on a public dataset, compares their performance side-by-side, and lets users tune hyperparameters in real time. Built entirely in VS Code with zero cost.

**The goal:** Demonstrate end-to-end ML skills — from data preprocessing to model evaluation to interactive visualization — which directly maps to the Entry-Level Python/AI Engineer role.

---

## 2. Problem Statement

Interviewers want to see that you can:
- Load and preprocess real data
- Train and evaluate multiple models fairly
- Communicate model performance clearly
- Build something a non-technical person can interact with

This project checks all four boxes.

---

## 3. Target User

You — the developer — using it as a portfolio piece. Secondary: interviewers and hiring managers who will be shown a live demo or a screen recording.

---

## 4. Tech Stack

| Layer | Tool | Why |
|---|---|---|
| Language | Python 3.10+ | Core requirement of the job |
| ML | scikit-learn | Industry standard, required in job posting |
| Data | Pandas, NumPy | Required in job posting |
| UI | Streamlit | Fastest way to build ML dashboards in Python |
| Charts | Plotly | Interactive, beautiful, free |
| Dataset | scikit-learn built-in (no download needed) | Zero setup |

**All free. All installable with pip.**

---

## 5. Features

### 5.1 Dataset Selection
- User picks from 3 built-in datasets: Iris, Wine, Breast Cancer
- Dataset stats shown (rows, columns, class distribution)

### 5.2 Model Training
- 5 models trained simultaneously:
  - Logistic Regression
  - Random Forest
  - Support Vector Machine (SVM)
  - K-Nearest Neighbors (KNN)
  - Gradient Boosting
- Train/test split slider (60/40 to 90/10)
- Random seed control for reproducibility

### 5.3 Hyperparameter Tuning (Sidebar)
- Random Forest: n_estimators, max_depth
- KNN: n_neighbors
- SVM: C value, kernel type
- Gradient Boosting: n_estimators, learning_rate

### 5.4 Metrics Dashboard
- Accuracy, Precision, Recall, F1 Score for every model
- Sortable comparison table (highlight best model in each column)
- ROC-AUC Curves (all models on one chart)
- Confusion Matrix (per model, clickable)

### 5.5 Feature Importance
- Bar chart of feature importances (for tree-based models)
- Feature correlation heatmap

### 5.6 Visual Design
- Dark theme matching brand palette
- Colors: #10002b · #3c096c · #7b2cbf · #c77dff · #e0aaff
- Plotly charts styled to match palette
- Responsive layout using Streamlit columns

---

## 6. Folder Structure

```
ml-dashboard/
│
├── app.py                    # Main Streamlit entry point
├── requirements.txt          # All pip dependencies
├── README.md                 # Setup and run instructions
├── PRD.md                    # This document
│
├── src/
│   ├── __init__.py
│   ├── components/
│   │   ├── __init__.py
│   │   ├── sidebar.py        # Sidebar controls & hyperparameters
│   │   ├── metrics_table.py  # Comparison table component
│   │   ├── roc_chart.py      # ROC curve chart component
│   │   ├── confusion.py      # Confusion matrix component
│   │   └── feature_chart.py  # Feature importance & correlation
│   │
│   └── utils/
│       ├── __init__.py
│       ├── data_loader.py    # Load & preprocess datasets
│       ├── trainer.py        # Train all models, return results
│       └── metrics.py        # Compute all evaluation metrics
│
└── assets/
    └── style.css             # Custom CSS overrides for Streamlit
```

---

## 7. Pages / Sections

| Section | Content |
|---|---|
| Header | App title, dataset picker, train button |
| Sidebar | All hyperparameter sliders and selectors |
| Overview Tab | Dataset summary, class distribution pie chart |
| Model Comparison Tab | Metrics table, bar chart of accuracy per model |
| ROC Curves Tab | All models' ROC curves on one plot |
| Confusion Matrix Tab | Dropdown to pick model, shows its confusion matrix |
| Feature Analysis Tab | Feature importance bars + correlation heatmap |

---

## 8. Acceptance Criteria

- [ ] App runs with `streamlit run app.py`
- [ ] All 5 models train without errors on all 3 datasets
- [ ] Metrics table correctly shows Accuracy, Precision, Recall, F1
- [ ] Changing a hyperparameter slider retrains and updates charts
- [ ] ROC curve chart shows all models color-coded
- [ ] Confusion matrix updates when model dropdown changes
- [ ] App loads in under 5 seconds on a standard laptop

---

## 9. Setup Instructions (Quick Reference)

```bash
# 1. Clone or create the project folder
cd ml-dashboard

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

---

## 10. What This Demonstrates to Interviewers

| Job Requirement | How This Project Covers It |
|---|---|
| Strong Python foundation | Entire project is Python |
| scikit-learn, Pandas, NumPy | Core libraries used throughout |
| Supervised ML concepts | Train/eval loop with 5 classifiers |
| Data pipelines | data_loader.py handles full preprocessing |
| Clean, efficient code | Modular components, separated concerns |
| Communication skills | Interactive UI explains every metric |
| Problem-solving | Feature engineering + model comparison logic |
