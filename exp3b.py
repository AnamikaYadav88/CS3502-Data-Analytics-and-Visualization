import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score

# Load datasets
uci_diabetes = pd.read_csv("uci_diabetes.csv")
pima_diabetes = pd.read_csv("pima_diabetes.csv")

# Display first few rows
print("UCI Diabetes Dataset Sample:")
print(uci_diabetes.head())

print("\nPima Diabetes Dataset Sample:")
print(pima_diabetes.head())


# -----------------------------
# Linear Regression
# -----------------------------
def linear_regression_analysis(df, x_column, y_column):

    X = df[[x_column]]
    y = df[y_column]

    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)

    r2 = r2_score(y, y_pred)

    print(f"\nLinear Regression ({x_column} vs {y_column})")
    print("R² Score:", round(r2,4))

    plt.figure(figsize=(6,4))
    plt.scatter(X, y, label="Actual Data")
    plt.plot(X, y_pred, color="red", label="Regression Line")
    plt.xlabel(x_column)
    plt.ylabel(y_column)
    plt.title(f"{x_column} vs {y_column}")
    plt.legend()


# Perform Linear Regression
linear_regression_analysis(uci_diabetes,"Glucose","BMI")
linear_regression_analysis(pima_diabetes,"Glucose","BMI")


# -----------------------------
# Logistic Regression
# -----------------------------
def logistic_regression_analysis(df):

    features=["Glucose","BloodPressure","BMI","Age"]

    X=df[features]
    y=df["Outcome"]

    X_train,X_test,y_train,y_test=train_test_split(
        X,y,test_size=0.2,random_state=42
    )

    model=LogisticRegression(max_iter=1000)

    model.fit(X_train,y_train)

    y_pred=model.predict(X_test)

    accuracy=accuracy_score(y_test,y_pred)

    print("\nLogistic Regression Accuracy:",
          round(accuracy,4))


logistic_regression_analysis(uci_diabetes)
logistic_regression_analysis(pima_diabetes)

# Show both linear regression graphs together
plt.show()