import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load the Iris dataset
iris = load_iris()

# Create DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = [iris.target_names[i] for i in iris.target]

# Display basic information
print("Basic Information:")
df.info()

# Display summary statistics
print("\nSummary Statistics:")
print(df.describe())

# Species count
print("\nSpecies Count:")
print(df["species"].value_counts())

# ---------------- Histogram ----------------
df.hist(figsize=(8, 6), edgecolor="black")
plt.suptitle("Feature Distributions")
plt.tight_layout()
plt.show()

# ---------------- Box Plot ----------------
plt.figure(figsize=(6, 5))
sns.boxplot(data=df, x="species", y="sepal length (cm)")
plt.title("Sepal Length Comparison")
plt.show()

# ---------------- Pair Plot ----------------
sns.pairplot(df, hue="species")
plt.show()

print("\nExperiment Completed Successfully.")