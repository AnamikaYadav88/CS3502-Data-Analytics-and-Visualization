import pandas as pd
import numpy as np
from scipy.stats import norm

# Load Dataset
df = pd.read_csv("uci_diabetes.csv")

# Select the feature
sample = df["Glucose"]

# Population mean (Hypothesized Mean)
population_mean = 120

# Sample statistics
sample_mean = sample.mean()
sample_std = sample.std(ddof=1)
n = len(sample)

# Calculate Z-statistic
z_stat = (sample_mean - population_mean) / (sample_std / np.sqrt(n))

# Two-tailed p-value
p_value = 2 * (1 - norm.cdf(abs(z_stat)))

# Display Results
print("===== One Sample Z-Test =====")
print(f"Sample Size          : {n}")
print(f"Sample Mean          : {sample_mean:.2f}")
print(f"Population Mean (H0) : {population_mean}")
print(f"Standard Deviation   : {sample_std:.2f}")
print(f"Z Statistic          : {z_stat:.4f}")
print(f"P-value              : {p_value:.6f}")

# Decision
alpha = 0.05

if p_value < alpha:
    print("\nResult: Reject the Null Hypothesis (H0)")
    print("There is a significant difference between the sample mean and the population mean.")
else:
    print("\nResult: Fail to Reject the Null Hypothesis (H0)")
    print("There is no significant difference between the sample mean and the population mean.")