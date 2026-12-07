# Advanced Machine Learning (MAI511-2) – Lab Repository

**Student:** Olivia (Roll 534) · **Total size:** ~24 MB · **Stack:** Python, scikit-learn, pandas, matplotlib/seaborn, Keras/TensorFlow, SciPy, Streamlit

Ten labs plus one activity, covering regression, regularisation, feature selection, dimensionality reduction, neural networks, clustering and reinforcement learning. Each lab folder contains a Jupyter notebook (`Olivia_534_LabN.ipynb`) and, for most, an exported PDF.

## Overview

| # | Topic | Dataset | Size |
|---|-------|---------|------|
| Activity 1 | Weather prediction with regression | Weather prediction dataset (CSV) | 3.0 MB |
| Lab 1 | Linear regression | CarPrice | 0.6 MB |
| Lab 2 | Lasso and Ridge regression | Maternal births | 0.9 MB |
| Lab 3 | Feature selection and reduction | Auto MPG, Titanic | 0.8 MB |
| Lab 4 | PCA, LDA and ICA | Breast Cancer (sklearn) | 3.6 MB |
| Lab 5 | Single-layer perceptron | Logic gates, GDM risk | 0.5 MB |
| Lab 6 | Multi-layer perceptron (Keras) | Breast Cancer (sklearn) | 0.1 MB |
| Lab 7 | K-Means and K-Medoids | Breast Cancer (sklearn) | 2.6 MB |
| Lab 8 | Hierarchical clustering | GDM risk (16 records) | 6.2 MB |
| Lab 9 | Clustering quality evaluation | Wine (sklearn) | 5.1 MB |
| Lab 10 | 10-armed bandit | Simulated | 1.1 MB |

## Folder details

### ACTIVITY1 – Weather Regression
Predicts weather values using Linear, Ridge and Lasso regression, with MSE, MAE and R² for comparison.
- `weather_regression_activity.ipynb`, `weather_prediction_dataset.csv`

### LAB 1 – Linear Regression
Exploratory data analysis and a linear regression model to predict car prices, evaluated with MAE, MSE and R².
- `Olivia_534_Lab1.ipynb`, `olivia_534.py`, `CarPrice_Assignment.csv`

### LAB 2 – Lasso and Ridge Regression
Predicts baby birth weight, and drops leaky columns such as `lowbirthweight`. Compares Linear, Lasso, Ridge and ElasticNet using cross-validation and GridSearchCV.
- `lasso_ridge_regression.ipynb`, `olivia_534_lab2.py` (Streamlit app), `maternal_births.csv`, `requirements.txt`, `.streamlit/config.toml`

### LAB 3 – Feature Selection and Reduction
Regression on Auto MPG and classification on Titanic, using variance threshold, sequential selection, factor analysis and polynomial features. Compares SGD models, pipelines and K-Fold CV.
- `Olivia_534_Lab3.ipynb`, `olivia_534_lab3.py` (Streamlit app), `auto_mpg.csv`, `titanic.csv`, `requirements.txt`, `__pycache__/` (safe to delete)

### LAB 4 – PCA, LDA and ICA
Compares three dimensionality reduction methods on 569 patients with 30 features. PCA kept 95.2% variance in 10 components (97.7% accuracy). LDA gave the best class separation (silhouette 0.68).
- `Olivia_534_Lab4.ipynb/.pdf`, `olivia_534_lab4.py`, `Lab4_Analysis_and_Discussion_Notes.md`, `olivia_534_lab4(Analysis).docx/.pdf`

### LAB 5 – Single Layer Perceptron
Builds a perceptron for AND, OR, NAND and XOR (which it cannot solve), then applies it to a gestational diabetes risk dataset.
- `Olivia_534_Lab5.ipynb`, `Olivia_534_Lab5.py` (Streamlit app), `gdm_risk_dataset.csv`

### LAB 6 – Multi-Layer Perceptron
Builds and trains a Keras MLP to classify tumours as malignant or benign, then inspects its parameters and metrics.
- `Olivia_534_Lab6.ipynb`

### LAB 7 – K-Means and K-Medoids
Clusters the breast cancer data, picks the best K, and compares the two methods using silhouette and Davies-Bouldin scores. PCA is used for 2D plots only.
- `Olivia_534_Lab7.ipynb/.pdf`

### LAB 8 – Hierarchical Clustering
Agglomerative and divisive (Bisecting K-Means) clustering on a small GDM dataset. Uses dendrograms, cophenetic correlation and Adjusted Rand Index.
- `Olivia_534_Lab8.ipynb/.pdf`, `gdm_risk_dataset.csv`

### LAB 9 – Clustering Quality Evaluation
Wine product-grouping pipeline: Hopkins statistic, elbow and silhouette for K, then K-Means scored with Silhouette, Davies-Bouldin, Calinski-Harabasz and ARI.
- `Olivia_534_Lab9.ipynb`, `Olivia_534_Lab9..pdf`

### LAB 10 – 10-Armed Bandit
Compares greedy and epsilon-greedy agents on the 10-armed testbed using incremental Q-value updates.
- `Olivia_534_Lab10.ipynb/.pdf`

### Root files
- `Olivia_534_AML_LabManual.docx` – combined lab manual
- `~$ivia_534_AML_LabManual.docx` – temporary Word lock file (junk, safe to delete)

## Running

```bash
pip install -r "LAB 3/requirements.txt"     # pandas, scikit-learn, streamlit etc.
streamlit run "LAB 2/olivia_534_lab2.py"    # Labs 2, 3 and 5 have Streamlit apps
jupyter notebook                            # open any LabN notebook
```
Lab 6 also needs `tensorflow`.

## Cleanup (after evaluations)

Everything here can be regenerated from the code, and datasets are public. To free the space:

```powershell
Remove-Item -Recurse -Force "d:\ADVANCED ML"
```

If you want to keep anything first, the deliverables worth saving are `Olivia_534_AML_LabManual.docx` and the PDFs, which total only a few MB. The notebooks themselves are large only because of embedded plot outputs.
# ADVANCED-MACHINE-LEARNING_MAI511-2
