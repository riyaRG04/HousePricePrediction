# 🏡 House Price Prediction System

An end-to-end Machine Learning application that predicts house prices using regression techniques. The project combines data preprocessing, model training, hyperparameter optimization, a REST API, and an interactive Streamlit interface.

Users can enter property details and receive an estimated house price through the web application.

## 🚀 Project Overview

This project uses the **King County House Sales dataset** to explore and develop machine learning models for predicting residential property prices.

The project started with experimenting with different regression techniques and understanding concepts such as gradient descent, polynomial regression, overfitting, and regularization. It was subsequently extended into a complete prediction application.

### Key Features

- Exploratory analysis and regression experiments using Jupyter Notebooks.
- Data preprocessing and feature engineering using Scikit-learn pipelines.
- Comparison of multiple regression algorithms.
- Hyperparameter tuning using GridSearchCV and 5-fold cross-validation.
- Model evaluation using R² and Mean Absolute Error (MAE).
- Trained model serialization using Joblib.
- REST API development using FastAPI.
- Interactive house price estimation interface using Streamlit.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Backend API | FastAPI |
| Frontend | Streamlit |
| API Server | Uvicorn |
| Testing | Pytest, HTTPX |
| Development | Jupyter Notebook, Git, GitHub |

## 📂 Project Structure

```text
HousePricePrediction/
│
├── app/
│   └── streamlit_app.py       # Interactive web interface
│
├── data/
│   └── kc_house_data.csv      # King County housing dataset
│
├── models/
│   ├── model.joblib           # Trained ML model
│   └── metadata.json          # Model metrics and metadata
│
├── notebooks/
│   ├── A1_SimpleLinearRegression.ipynb
│   ├── A1_LinearRegression_diffFeatures.ipynb
│   ├── A2_GradientDescent.ipynb
│   ├── Housepriceprediction_regularization.ipynb
│   └── Overfitting_Regularization_sklearn.ipynb
│
├── src/
│   ├── __init__.py
│   ├── train.py               # Model training pipeline
│   └── api.py                 # FastAPI prediction endpoints
│
├── tests/
│   └── test_api.py            # API tests
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 📊 Dataset

The project uses the King County House Sales dataset, containing residential property sales information from King County, Washington, USA.

**Target variable:** `price`

Selected input features include:

- Bedrooms and bathrooms
- Living area and lot size
- Number of floors
- Waterfront and property view
- Property condition and grade
- Above-ground and basement square footage
- Year built
- Latitude and longitude
- Zipcode

Data preprocessing includes handling missing values, removing extreme bedroom-count outliers, and converting zipcode into a categorical feature.

## 🧠 Machine Learning Workflow

### 1. Data Preprocessing

- Load the housing dataset using Pandas.
- Remove rows with missing values in selected features and target.
- Filter out records with 20 or more bedrooms.
- Convert zipcode into a categorical variable.
- Split the dataset into training and testing sets (80:20).

### 2. Feature Engineering

A Scikit-learn preprocessing pipeline is used:

- `StandardScaler` for numerical feature scaling.
- `PolynomialFeatures` (degree 2) to capture nonlinear feature relationships.
- `OneHotEncoder` for categorical zipcode encoding.
- `TransformedTargetRegressor` to apply logarithmic transformation to the target variable and inverse transformation to predictions.

### 3. Model Training and Selection

Three model configurations are evaluated:

| Model | Technique |
|---|---|
| Ridge Regression | L2 regularization |
| Polynomial Ridge | Degree-2 polynomial features with Ridge regularization |
| Gradient Boosting Regressor | Ensemble of decision trees |

`GridSearchCV` with 5-fold cross-validation is used to tune model hyperparameters.

The model with the highest cross-validation R² score is selected for final evaluation on the held-out test set.

### 4. Model Evaluation

The models are evaluated using:

- **R² Score:** Measures how well the model explains variation in house prices.
- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted prices.

The currently saved model metadata records the following results:

| Metric | Result |
|---|---:|
| Selected Model | Gradient Boosting Regressor |
| R² Score | 0.8944 |
| Mean Absolute Error | $67,823.17 |

These values correspond to the saved model's recorded evaluation results and may change when the model is retrained.

## 🏗️ Application Architecture

The application consists of three main components:

1. **Streamlit Frontend:** Provides an interactive interface for entering house characteristics.
2. **FastAPI Backend:** Exposes endpoints for health checks, available zipcodes, and house price predictions.
3. **Machine Learning Model:** Loads the trained model and generates predictions based on user-provided property details.

### Prediction Flow

```text
User
  |
  v
Streamlit Interface
  |
  v
FastAPI Backend
  |
  v
Input Validation
  |
  v
Trained ML Model
  |
  v
Predicted House Price
  |
  v
Streamlit Displays Result
```

## 📚 Learning Outcomes

Through this project, I explored and implemented:

- Simple and multiple linear regression.
- Gradient descent optimization.
- Polynomial feature engineering.
- Overfitting and regularization.
- Ridge regression and hyperparameter tuning.
- Cross-validation and model evaluation.
- Scikit-learn preprocessing and prediction pipelines.
- Model serialization and reuse.
- REST API development using FastAPI.
- Interactive application development using Streamlit.

## 👩‍💻 Author

**Riya Gupta**

- GitHub: [@riyaRG04](https://github.com/riyaRG04)
- Project Repository: [HousePricePrediction](https://github.com/riyaRG04/HousePricePrediction)

---

*This project is developed for learning and demonstrating end-to-end machine learning and application development workflows.*