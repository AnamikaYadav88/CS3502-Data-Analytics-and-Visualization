# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA

# Load Dataset
diabetes_data = pd.read_csv("diabetes.csv")

# Display First Five Rows
print(diabetes_data.head())

# Plot Time Series Data
plt.figure(figsize=(12, 5))
plt.plot(diabetes_data["Glucose"], color="blue", label="Glucose Level")
plt.xlabel("Index")
plt.ylabel("Glucose Level")
plt.title("Time Series of Glucose Levels")
plt.legend()
plt.show()

# Seasonal Decomposition
decomposition = seasonal_decompose(
    diabetes_data["Glucose"],
    model="additive",
    period=30
)

fig = decomposition.plot()
fig.set_size_inches(12, 8)
plt.tight_layout()
plt.show()

# Moving Average
diabetes_data["Glucose_MA"] = (
    diabetes_data["Glucose"]
    .rolling(window=7)
    .mean()
)

plt.figure(figsize=(12,5))

plt.plot(
    diabetes_data["Glucose"],
    label="Original",
    alpha=0.4
)

plt.plot(
    diabetes_data["Glucose_MA"],
    color="red",
    linewidth=2,
    label="7-day Moving Average"
)

plt.title("Moving Average Smoothing")
plt.legend()
plt.show()

# Split Dataset
train_size = int(len(diabetes_data) * 0.8)

train = diabetes_data["Glucose"][:train_size]
test = diabetes_data["Glucose"][train_size:]

# ARIMA Model
model = ARIMA(train, order=(5,1,0))
fitted_model = model.fit()

# Forecast
forecast = fitted_model.forecast(steps=len(test))

# Forecast Plot
plt.figure(figsize=(12,5))

plt.plot(
    range(len(test)),
    test,
    label="Actual",
    color="blue"
)

plt.plot(
    range(len(test)),
    forecast,
    label="Forecast",
    color="red"
)

plt.xlabel("Index")
plt.ylabel("Glucose Level")
plt.title("ARIMA Model Forecasting")
plt.legend()

plt.show()