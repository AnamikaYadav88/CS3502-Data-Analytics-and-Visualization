import pandas as pd

# Load dataset
df = pd.read_csv("googleplaystore.csv")

# Display first and last 5 rows
print("First 5 Rows:")
print(df.head())

print("\nLast 5 Rows:")
print(df.tail())

# Display information
print("\nDataset Information:")
df.info()

# Summary statistics
print("\nSummary Statistics:")
print(df.describe())

# Handle missing values in Rating column
df["Rating"] = df["Rating"].fillna(df["Rating"].mean())

# Create a new column
df["Rating_x2"] = df["Rating"] * 2

# Series operations
rating_series = df["Rating"]
print("\nRating + 1:")
print(rating_series + 1)

# Filter rows
filtered_df = df[
    (df["Rating"] > 4.5) &
    (df["Reviews"].astype(str).str.isnumeric())
]

print("\nFiltered Data:")
print(filtered_df.head())

# Convert Reviews to numeric
df["Reviews"] = pd.to_numeric(df["Reviews"], errors="coerce")

# Grouping
grouped = df.groupby("Category")["Reviews"].mean()

print("\nAverage Reviews by Category:")
print(grouped)

# Sorting
sorted_df = df.sort_values(by="Rating", ascending=False)

print("\nTop Rated Apps:")
print(sorted_df[["App", "Rating"]].head())

# Boolean Masking
mask_df = df[df["Rating"] > df["Rating"].median()]

print("\nApps with Rating above Median:")
print(mask_df.head())

# Remove duplicates
df.drop_duplicates(inplace=True)

# Remove missing values
df.dropna(inplace=True)

# Create subset
subset = df[["App", "Category", "Rating"]]

# Save subset
subset.to_csv("filtered_data.csv", index=False)

# Summary statistics
print("\nTotal Rating:", df["Rating"].sum())
print("Average Rating:", df["Rating"].mean())
print("Standard Deviation:", df["Rating"].std())