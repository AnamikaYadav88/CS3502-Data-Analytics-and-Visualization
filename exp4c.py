import pandas as pd
from scipy.stats import ttest_ind

# Load Dataset
df = pd.read_csv("uci_diabetes.csv")

# Separate the two groups
diabetic = df[df["Outcome"] == 1]["Glucose"]
non_diabetic = df[df["Outcome"] == 0]["Glucose"]

# Perform Independent Two-Sample T-Test
t_stat, p_value = ttest_ind(diabetic, non_diabetic)

# Display Results
print("========== Independent Two-Sample T-Test ==========")
print("Diabetic Patients:", len(diabetic))
print("Non-Diabetic Patients:", len(non_diabetic))
print(f"T-Statistic : {t_stat:.4f}")
print(f"P-Value     : {p_value:.6f}")

# Decision
alpha = 0.05

if p_value < alpha:
    print("\nResult: Reject the Null Hypothesis (H₀)")
    print("There is a significant difference in Glucose levels between the two groups.")
else:
    print("\nResult: Fail to Reject the Null Hypothesis (H₀)")
    print("There is no significant difference in Glucose levels between the two groups.")