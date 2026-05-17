# 🏡 Ames Housing Price Prediction: Machine Learning Pipeline

## 📊 Project Overview
This project represents the culmination of Week 4 of the AI/ML Internship. The objective was to build, tune, and evaluate a robust machine learning pipeline capable of predicting house prices (`SalePrice`) using the Ames Housing dataset. The project demonstrates advanced techniques in feature engineering, mitigating the curse of dimensionality, applying L1/L2 regularization, and building leak-proof `scikit-learn` pipelines.

## 🗄️ Dataset
* **Source:** Ames Housing Dataset (Kaggle)
* **Target Variable:** `SalePrice` (Log-transformed during training for normal distribution)
* **Features:** 20 highly correlated/engineered features selected during Exploratory Data Analysis (EDA), including `OverallQual`, `GrLivArea`, and `TotalSF`.

## 🤖 Models Trained
During the experimentation phase, five distinct machine learning algorithms were trained and rigorously evaluated using 5-Fold Cross-Validation to ensure zero data leakage:

1. **Baseline Linear Regression:** Established a strong starting baseline (Test R² ~0.877).
2. **Polynomial Regression (Degrees 2 & 3):** Explored non-linear feature interactions (highlighting catastrophic overfitting at Degree 3 due to the curse of dimensionality).
3. **Ridge Regression (L2 Regularization):** Applied to penalize large weights and handle multicollinearity.
4. **Lasso Regression (L1 Regularization):** Utilized for automated feature selection (successfully drove redundant features like `TotRmsAbvGrd` exactly to zero).
5. **ElasticNet:** Combined L1 and L2 penalties to find the optimal balance between weight shrinkage and feature elimination.

## 🏆 Best Model Performance
The highest-performing model was the **Optimized Polynomial Ridge Pipeline**. By expanding features to a 2nd-degree polynomial and wrapping them in a pipeline with a strict Ridge penalty (Alpha = 10), the model successfully captured complex, non-linear synergies while preventing overfitting.

* **Best Model:** `Pipeline(PolynomialFeatures(degree=2) -> StandardScaler -> Ridge(alpha=10))`
* **Test R² Score:** `0.8837`
* **Test RMSE:** `$[Insert Dollar RMSE]` *(Derived by converting log-predictions back to USD via `np.expm1`)*

## 🛠️ Tools & Technologies Used
* **Language:** Python 3
* **Machine Learning:** `scikit-learn` (Pipelines, GridSearchCV, KFold, Regularization models)
* **Data Manipulation:** `pandas`, `numpy`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Model Serialization:** `joblib`

## 📈 Evaluation Dashboard
Below is the comprehensive evaluation dashboard summarizing actual vs. predicted performance, residual diagnostics, cross-validation stability, coefficient importance, and learning curves for the final models.

![Week 4 Evaluation Dashboard](week4_dashboard.png)
