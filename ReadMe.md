# 🏡 House Price Prediction using Polynomial Regression and Ridge Regularization

This project aims to predict housing prices using various regression techniques, including:
- Simple Linear Regression
- Polynomial Regression (up to degree 15)
- Ridge Regression (L2 Regularization)
- K-Fold Cross Validation

The dataset used is the **King County housing dataset**, which includes features like square footage, price, number of bedrooms, and more.

---

## 📁 Project Structure

- `A1_SimpleLinearRegression.ipynb` — Basic linear regression with one feature (`sqft_living`)
- `A1_LinearRegression_diffFeatures` - Basic Linear regression with multiple features 
- `A2_GradientDescent.ipynb` — Gradient descent for linear regression
- `Housepriceprediction_regularization.ipynb` — Polynomial regression + ridge regularization
- `Overfitting_Regularization_sklearn.ipynb` — Regularization and overfitting analysis using scikit-learn
- `kc_house_data.csv`, `kc_house_train_data.csv`, etc. — Provided datasets

---

## 📊 Dataset

- **Source**: King County House Sales data (Seattle, WA)
- **Features**:
  - `sqft_living`: Living area size in square feet
  - `price`: Price of the house (target variable)
  - `bedrooms`, `bathrooms`, etc.

---

## ⚙️ Techniques Used

- **Polynomial Regression** (up to degree 15)
- **Ridge Regularization** with different L2 penalties
- **LOO Cross Validation, K-Fold Cross Validation** to select the best L2 penalty
- **RSS (Residual Sum of Squares)** evaluation on test data

---

## 🔍 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/riyaRG04/Regression_HousePricePrediction.git
   cd Regression_HousePricePrediction
