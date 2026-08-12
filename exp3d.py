import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score

# Load datasets
uci_diabetes = pd.read_csv("uci_diabetes.csv")
pima_diabetes = pd.read_csv("pima_diabetes.csv")

# Columns for statistical analysis
columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

# ----------------------------
# Univariate Analysis
# ----------------------------
def univariate_analysis(df):
    stats = {}

    for col in columns:
        stats[col] = {
            "Mean": np.mean(df[col]),
            "Median": np.median(df[col]),
            "Std Dev": np.std(df[col], ddof=1),
            "Skewness": skew(df[col]),
            "Kurtosis": kurtosis(df[col])
        }

    return pd.DataFrame(stats).T

# ----------------------------
# Linear Regression
# ----------------------------
def linear_regression(df):

    X = df[["Glucose"]]
    y = df["BMI"]

    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)

    return r2_score(y, y_pred)

# ----------------------------
# Logistic Regression
# ----------------------------
def logistic_regression(df):

    features = ["Glucose", "BloodPressure", "BMI", "Age"]

    X = df[features]
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    return accuracy_score(y_test, y_pred)

# ----------------------------
# Multiple Regression
# ----------------------------
def multiple_regression(df):

    X = df[["Glucose", "BloodPressure", "Age"]]
    y = df["BMI"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    return r2_score(y_test, y_pred)

# ----------------------------
# Perform Analysis
# ----------------------------
uci_uni = univariate_analysis(uci_diabetes)
pima_uni = univariate_analysis(pima_diabetes)

uci_linear = linear_regression(uci_diabetes)
pima_linear = linear_regression(pima_diabetes)

uci_logistic = logistic_regression(uci_diabetes)
pima_logistic = logistic_regression(pima_diabetes)

uci_multiple = multiple_regression(uci_diabetes)
pima_multiple = multiple_regression(pima_diabetes)

# ----------------------------
# Display Results
# ----------------------------
print("\n========== UNIVARIATE ANALYSIS ==========")
print("\nUCI Diabetes Dataset")
print(uci_uni)

print("\nPima Diabetes Dataset")
print(pima_uni)

print("\n========== MODEL COMPARISON ==========")

comparison = pd.DataFrame({
    "Dataset": ["UCI Diabetes", "Pima Diabetes"],
    "Linear Regression R²": [uci_linear, pima_linear],
    "Logistic Regression Accuracy": [uci_logistic, pima_logistic],
    "Multiple Regression R²": [uci_multiple, pima_multiple]
})

print(comparison)