# Explainable AI for Financial Security: An Interpretable Machine Learning Framework for Credit Card Fraud Detection

This project implements an **end-to-end fraud detection pipeline** with **Explainable AI (XAI)** using SHAP and LIME.  
The dissertation experiments are based on the **Kaggle Credit Card Fraud dataset**, while the provided code uses a **synthetic version** with the same schema and fraud ratio for reproducibility.  

---

## Structure
- **notebooks/**
  - `fraud-xai-full-pipeline-with-gcp-deployment.ipynb` : Interactive Jupyter Notebook version of the full fraud detection pipeline. It guides 
    step-by-step execution including:
    • Dataset loading (synthetic dataset aligned with Kaggle schema)  
    • Preprocessing (scaling + SMOTE)  
    • Exploratory Data Analysis (class distribution, PCA scatter, correlation heatmap, feature histograms)  
    • Model training with multiple algorithms (Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost)  
    • Hyperparameter tuning (GridSearchCV + Optuna)  
    • Evaluation (metrics, confusion matrices, ROC/PR curves, PR-AUC)  
    • Explainability (SHAP + LIME visualizations)  
    • Deployment blueprint (`deploy_to_gcp`) – demonstrates how trained models can be uploaded, deployed, and monitored in Google Cloud Platform.  
    ➝ Designed for experimentation, visualization, and iterative exploration inside a notebook environment.  

- **scripts/**
  - `fraud-xai-full-pipeline-with-gcp-deployment.py` : Automated script version of the same end-to-end pipeline. Runs non-interactively to generate 
    all artifacts and reports in one go, including:
    • Dataset summaries and statistics  
    • EDA plots (class balance, correlation heatmaps, feature histograms, PCA scatter, amount distributions)  
    • Model results tables (precision, recall, F1, ROC-AUC, PR-AUC, training times)  
    • GridSearchCV/Optuna hyperparameter tuning outputs  
    • Comparative evaluation tables (confusion matrices, performance summaries)  
    • Explainability outputs (SHAP dependence plots, force plots, and LIME case explanations)  
    • Placeholders for conceptual diagrams (system architecture, CRISP-DM, UML, etc.)  
    • Deployment blueprint (`deploy_to_gcp`) – reproducible function added for packaging models and defining GCP deployment workflow.  
    ➝ All results are saved to **C:\MSc-DS_Dissertation-Package\fraud_xai_figures\**, making the pipeline suitable for reproducible runs, automation, and deployment preparation.  

- **requirements.txt** : Python package list  
- **environment.yml** : Conda environment specification  

---

## Environment Setup

### Using Conda
```bash
conda env create -f environment.yml
conda activate fraud-detection-xai
```

### Using Pip
```bash
pip install -r requirements.txt
```

---

## How to Run

### 1. Run the unified Jupyter Notebook
```bash
jupyter notebook fraud-xai-full-pipeline-with-gcp-deployment.ipynb
```

### 2. Run the unified Python script
```bash
python fraud-xai-full-pipeline-with-gcp-deployment.py
```

---

## Dataset
- Dissertation experiments: Kaggle Credit Card Fraud dataset (2013).
- Code implementation: Synthetic dataset (50,000 rows, 28 PCA-like features, Time, Amount, Class) generated with ~0.172% fraud ratio to match 
  Kaggle.
  
---

## Explainability
- **SHAP**: Provides global + local interpretability of model predictions.  
- **LIME**: Provides case-by-case explanations for fraud detection decisions. 

Both are demonstrated in:
- Notebook: fraud-xai-full-pipeline-with-gcp-deployment.ipynb
- Script: fraud-xai-full-pipeline-with-gcp-deployment.py

---

## Deployment
The pipeline includes a deployment blueprint function (deploy_to_gcp) showing how the trained model can be uploaded, deployed, and monitored in Google Cloud Vertex AI. 
This requires a GCP account, bucket, and service credentials.  

---

## Outputs
- Classification metrics (Precision, Recall, F1-score, ROC-AUC, PR-AUC).  
- Confusion matrices for each model.  
- SHAP summary & force plots.  
- LIME explanations for individual transactions.  

---

## Notes
- This project is aligned with the **M.Sc. Data Science Dissertation** requirements.  
- Synthetic dataset ensures reproducibility without Kaggle dependency, while maintaining schema and fraud ratio fidelity.

---
