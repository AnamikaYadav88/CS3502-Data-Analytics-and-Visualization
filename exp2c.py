import pandas as pd

# -----------------------------
# Read data from CSV (Text File)
# -----------------------------
text_df = pd.read_csv("googleplaystore.csv")

print("===== CSV FILE =====")
print(text_df.head())

# ---------------------------------------
# Create an Excel file (only first time)
# ---------------------------------------
text_df.head(20).to_excel("sample_data.xlsx", index=False)

# -----------------------------
# Read data from Excel
# -----------------------------
excel_df = pd.read_excel("sample_data.xlsx")

print("\n===== EXCEL FILE =====")
print(excel_df.head())

# -----------------------------
# Read data from Web
# -----------------------------
url = "https://raw.githubusercontent.com/cs109/2014_data/master/countries.csv"

web_df = pd.read_csv(url)

print("\n===== WEB DATA =====")
print(web_df.head())

# -----------------------------
# Handle Missing Values
# -----------------------------
text_df.ffill(inplace=True)
excel_df.bfill(inplace=True)
web_df.dropna(inplace=True)

# -----------------------------
# Save Processed Files
# -----------------------------
text_df.to_csv("processed_text.csv", index=False)
excel_df.to_excel("processed_excel.xlsx", index=False)

print("\nFiles saved successfully!")