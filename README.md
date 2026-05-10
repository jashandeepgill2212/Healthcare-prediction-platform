# 🏥 Healthcare Prediction Platform

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikit-learn" />
  <img src="https://img.shields.io/badge/XGBoost-Boosting-red?style=for-the-badge" />
  <img src="https://img.shields.io/badge/SHAP-Explainability-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?style=for-the-badge&logo=jupyter" />
</p>

> A comprehensive machine learning pipeline combining **Regression** and **Classification** on real-world healthcare datasets — with full EDA, feature engineering, model comparison, and SHAP explainability.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Modules](#-modules)
- [Project Structure](#-project-structure)
- [Datasets](#-datasets)
- [Models Used](#-models-used)
- [Results](#-results)
- [Installation](#-installation)
- [Usage](#-usage)
- [Technologies](#-technologies)
- [Author](#-author)

---

## 🔍 Overview

This platform tackles three real-world healthcare prediction problems in a single, unified Jupyter notebook. Each module follows a complete ML pipeline:

1. **Data loading & exploration** (EDA, visualizations, correlation analysis)
2. **Feature engineering** (interaction terms, domain-specific transformations)
3. **Model training & comparison** (7 models per task)
4. **Best model deep-dive** (residuals, ROC curve, confusion matrix)
5. **SHAP explainability** (feature impact analysis)
6. **Prediction demo** (real patient examples)

---

## 📦 Modules

| Module | Task | Dataset | Target |
|--------|------|---------|--------|
| **Module 1** 💰 | Regression | Insurance | Medical Charges (USD) |
| **Module 2** 🩺 | Classification | Diabetes | Diabetic / Non-Diabetic |
| **Module 3** ❤️ | Classification | Heart Disease | Disease Present / Absent |
| **Module 4** 📊 | Summary | All | Platform-wide comparison |

---

## 📁 Project Structure

```
healthcare-prediction-platform/
│
├── Healthcare_Prediction_Platform.ipynb   # Main notebook (all 3 modules)
│
├── data/
│   ├── insurance.csv                      # Medical insurance cost dataset
│   ├── diabetes.csv                       # Pima Indians diabetes dataset
│   └── heart.csv                          # Cleveland heart disease dataset
│
├── outputs/                               # Generated plots (auto-created on run)
│   ├── insurance_eda.png
│   ├── regression_comparison.png
│   ├── diabetes_results.png
│   ├── diabetes_comparison.png
│   ├── heart_eda.png
│   ├── heart_results.png
│   └── platform_summary.png
│
├── requirements.txt                       # Python dependencies
├── .gitignore
└── README.md
```

---

## 📊 Datasets

### 💰 Insurance Dataset (`insurance.csv`)
- **Source:** [Kaggle — Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- **Size:** 1,338 rows × 7 features
- **Features:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`
- **Target:** `charges` (annual medical cost in USD)

### 🩺 Diabetes Dataset (`diabetes.csv`)
- **Source:** [Pima Indians Diabetes Database — UCI/Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- **Size:** 768 rows × 9 features
- **Features:** `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`
- **Target:** `Outcome` (0 = Non-Diabetic, 1 = Diabetic)

### ❤️ Heart Disease Dataset (`heart.csv`)
- **Source:** [Heart Disease UCI — Kaggle](https://www.kaggle.com/datasets/ronitf/heart-disease-uci)
- **Size:** 303 rows × 14 features
- **Features:** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`
- **Target:** `target` (0 = No Disease, 1 = Heart Disease)

---

## 🤖 Models Used

### Regression (Module 1)
| Model | Notes |
|-------|-------|
| Linear Regression | Baseline |
| Ridge Regression | L2 regularization |
| Lasso Regression | L1 regularization + feature selection |
| Decision Tree | Non-linear, interpretable |
| Random Forest | Ensemble — bagging |
| Gradient Boosting | Sequential ensemble |
| **XGBoost** ⭐ | Best performer |

### Classification (Modules 2 & 3)
| Model | Notes |
|-------|-------|
| Logistic Regression | Linear baseline |
| Decision Tree | Non-linear, interpretable |
| Random Forest | Ensemble — bagging |
| Gradient Boosting | Sequential ensemble |
| **XGBoost** ⭐ | Best performer |
| SVM (RBF kernel) | Margin-based |
| K-Nearest Neighbors | Instance-based |

---

## 📈 Results

### Module 1 — Insurance Cost Regression
| Metric | Best Model (XGBoost) |
|--------|---------------------|
| R² Score | ~0.89 |
| RMSE | ~$4,200 |
| MAE | ~$2,500 |

> **Key insight:** Smoker status and `BMI × Smoker` interaction are the strongest cost drivers (SHAP-verified).

### Module 2 — Diabetes Classification
| Metric | Best Model (XGBoost) |
|--------|---------------------|
| Accuracy | ~0.79 |
| F1 Score | ~0.72 |
| ROC-AUC | ~0.84 |

> **Key insight:** Glucose level is the #1 SHAP feature. Engineered feature `Glucose × BMI` improved recall significantly.

### Module 3 — Heart Disease Classification
| Metric | Best Model (XGBoost) |
|--------|---------------------|
| Accuracy | ~0.87 |
| F1 Score | ~0.87 |
| ROC-AUC | ~0.93 |

> **Key insight:** `thalach` (max heart rate) and `cp` (chest pain type) are the most critical clinical features.

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/healthcare-prediction-platform.git
cd healthcare-prediction-platform
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter
```bash
jupyter notebook Healthcare_Prediction_Platform.ipynb
```

---

## 🚀 Usage

1. Make sure all three CSV files are in the same directory as the notebook (or inside `data/` — update the paths in the first cell if so).
2. Run all cells top-to-bottom (`Kernel → Restart & Run All`).
3. All plots are saved automatically as `.png` files in the working directory.

### Quick prediction demo (inside notebook)
```python
# Diabetes prediction
label, prob = predict_diabetes(
    pregnancies=2, glucose=140, blood_pressure=80,
    skin_thickness=25, insulin=100, bmi=32.5,
    dpf=0.45, age=35
)
print(f"Result: {label} | Probability: {prob:.2%}")

# Insurance cost prediction
cost = predict_insurance(age=28, sex='male', bmi=26.5,
                          children=1, smoker='no', region='northwest')
print(f"Estimated annual cost: ${cost:,.2f}")
```

---

## 🛠 Technologies

| Library | Version | Purpose |
|---------|---------|---------|
| `numpy` | ≥1.23 | Numerical computing |
| `pandas` | ≥1.5 | Data manipulation |
| `scikit-learn` | ≥1.2 | ML models & preprocessing |
| `xgboost` | ≥1.7 | Gradient boosting |
| `shap` | ≥0.41 | Model explainability |
| `matplotlib` | ≥3.6 | Plotting |
| `seaborn` | ≥0.12 | Statistical visualization |
| `jupyter` | ≥1.0 | Notebook environment |

---

## 👤 Author

**Healthcare AI Lab**

- Built with ❤️ using Python & Scikit-learn
- Feel free to fork, star ⭐, and contribute!

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Made with 🩺 for better healthcare through machine learning
</p>
