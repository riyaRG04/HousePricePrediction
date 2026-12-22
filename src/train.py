import json, joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

NUM = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
       "waterfront", "view", "condition", "grade", "sqft_above",
       "sqft_basement", "yr_built", "lat", "long"]
CAT = ["zipcode"]
TARGET = "price"

# dropna() removes rows containing missing (NaN) values.
# subset specifies which columns should be checked.
df = pd.read_csv("data/kc_house_data.csv").dropna(subset=NUM + CAT + [TARGET])

# to remove outlier, house with much greater number of rooms will effect the model negatively
df = df[df.bedrooms < 20]

# Zipcode is a categorical feature hence needs to converted to string 
df["zipcode"] = df["zipcode"].astype(str)

X, y = df[NUM + CAT], df[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

# Machine Learning preprocesssing and regression pipeline 
def make(reg, poly=False):

    # Differences in feature scale can effect model training 
    steps = [("sc", StandardScaler())]

    # Polynomial Features don't add new information from outside the dataset. They create additional mathematical representations of existing features, allowing the model to learn relationships that a simple straight-line model might miss.
    # We use Polynomial Features to help a machine learning model learn more complex, non-linear relationships between input features and the target variable.
    if poly:
        steps.append(("poly", PolynomialFeatures(2, include_bias=False)))
        # Normally, PolynomialFeatures adds a constant feature of 1.
        # For example:
        # [1,x_1,x_2,x_1^2,x_1x_2,x_2^2]
        # But include_bias=False removes that constant column.
        # Why?
        # Because the regression estimator already handles the intercept by default (fit_intercept=True for common linear and Ridge regression estimators).
        # Therefore, we avoid adding a redundant constant feature.
        
    # pre : Performs numerical scaling, optional polynomial generation and categorical encoding.
    # reg : Trains the selected regression algorithm.
    pre = ColumnTransformer([("num", Pipeline(steps), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return TransformedTargetRegressor(Pipeline([("pre", pre), ("reg", reg)]),
                                      func=np.log1p, inverse_func=np.expm1)

candidates = {
    # Each dictionary entry contains a tuple with two elements
    # ( model_pipeline, hyperparameter_grid )

    # Ridge regression: Objective function : 
    # Loss = summation ((y - y')^2) + alpha(summation(beta)^2)
    # alpha = regularization strength
    # beta = model coefficient

    "ridge": (
        make(Ridge()), # Model Pipeline 
        {"regressor__reg__alpha": [0.1, 1, 10, 100]} # Hyperparameter_grid
        ),

    "poly2_ridge": (
        make(Ridge(), poly=True), 
        {"regressor__reg__alpha": [1, 10, 100, 1000]}
        ),

    # Gradient Boosting builds an ensemble of decision trees.
    "gbr": (
        make(GradientBoostingRegressor(random_state=42)),
            # controls the number of boosting stages (trees) in the model
            {"regressor__reg__n_estimators": [200, 400],
            # controls the maximum depth of the individual decision trees
             "regressor__reg__max_depth": [3, 4]}
        ),
}

# Calling make() creates the pipeline; it does not train the model immediately. 
# Training happens when we call:
# model.fit(X_train, y_train)

best, best_name, best_r2 = None, None, -1
for name, (est, grid) in candidates.items():
    # GridSearchCV is a Scikit-learn tool used for hyperparameter tuning.
    
    gs = GridSearchCV(est, grid, cv=5, scoring="r2", n_jobs=-1).fit(X_tr, y_tr)
    # est = make(Ridge()) (ML pipeline)
    # grid = This contains the hyperparameter values that GridSearchCV needs to experiment with
    # R² measures how well the model explains the variation in house prices.
    # Higher R² generally indicates better predictive performance.
    # n_jobs=-1 This tells Scikit-learn to use all available CPU cores for parallel execution where possible. It can make hyperparameter searching faster.

    print(name, round(gs.best_score_, 4), gs.best_params_)
    if gs.best_score_ > best_r2:
        best, best_name, best_r2 = gs.best_estimator_, name, gs.best_score_

pred = best.predict(X_te)
metrics = {"model": best_name, "r2": r2_score(y_te, pred),
           "mae": mean_absolute_error(y_te, pred)}
print(metrics)

joblib.dump(best, "models/model.joblib")
json.dump({"metrics": metrics,
           "zipcodes": sorted(X.zipcode.unique().tolist()),
           "defaults": X[NUM].median().to_dict()},
          open("models/metadata.json", "w"), indent=2)

