import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm

# Load Dataset
df = pd.read_csv("uci_diabetes.csv")

# Features to plot
features = ["Glucose", "BMI"]

# Create two subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, feature in zip(axes, features):

    # Mean and Standard Deviation
    mean = df[feature].mean()
    std = df[feature].std()

    # Histogram + KDE (Blue Curve)
    sns.histplot(
        df[feature],
        bins=10,
        stat="density",
        kde=True,          # <-- This adds the blue curve
        color="skyblue",
        edgecolor="black",
        ax=ax
    )

    # Normal Distribution Curve (Red Curve)
    x = np.linspace(df[feature].min(), df[feature].max(), 200)
    y = norm.pdf(x, mean, std)

    ax.plot(x, y, color="red", linewidth=2)

    ax.set_title(f"Normal Curve - {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Density")

plt.tight_layout()
plt.show()