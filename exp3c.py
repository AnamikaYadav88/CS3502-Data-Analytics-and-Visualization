# Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load the Datasets
uci_diabetes = pd.read_csv("uci_diabetes.csv")
pima_diabetes = pd.read_csv("pima_diabetes.csv")

# Select Relevant Features and Target Variable
features = ["Glucose", "BloodPressure", "Age"]
target = "BMI"

# Define Function for Multiple Regression Analysis
def multiple_regression_analysis(df, dataset_name):

    # Extract Features and Target Variable
    X = df[features]
    y = df[target]

    # Split Data into Training and Testing Sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    # Train the Model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Calculate R² Score
    r2 = r2_score(y_test, y_pred)

    print(f"\n{dataset_name}")
    print("Multiple Regression R² Score:", round(r2, 4))


# Perform Multiple Regression
multiple_regression_analysis(
    uci_diabetes,
    "UCI Diabetes Dataset"
)

multiple_regression_analysis(
    pima_diabetes,
    "Pima Indians Diabetes Dataset"
)