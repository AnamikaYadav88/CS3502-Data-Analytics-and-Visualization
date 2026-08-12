import pandas as pd
from scipy.stats import f_oneway

# Load Dataset
df = pd.read_csv("uci_diabetes.csv")

# Create Age Groups
group1 = df[df["Age"] < 30]["Glucose"]
group2 = df[(df["Age"] >= 30) & (df["Age"] < 50)]["Glucose"]
group3 = df[df["Age"] >= 50]["Glucose"]

# Perform One-Way ANOVA
f_statistic, p_value = f_oneway(group1, group2, group3)

# Display Results
print("========== One-Way ANOVA ==========")
print("Age Group < 30        :", len(group1))
print("Age Group 30 - 49     :", len(group2))
print("Age Group >= 50       :", len(group3))

print(f"\nF-Statistic : {f_statistic:.4f}")
print(f"P-Value     : {p_value:.6f}")

# Decision
alpha = 0.05

if p_value < alpha:
    print("\nResult: Reject the Null Hypothesis (H₀)")
    print("There is a significant difference in mean Glucose levels among the age groups.")
else:
    print("\nResult: Fail to Reject the Null Hypothesis (H₀)")
    print("There is no significant difference in mean Glucose levels among the age groups.")