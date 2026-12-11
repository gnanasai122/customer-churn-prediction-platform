
import pandas as pd

# 1. Load the original dataset
file_path = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

print("Original dataset shape:", df.shape)

# 2. Convert blank spaces into missing values
df["TotalCharges"] = df["TotalCharges"].str.strip()

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# 3. Check missing values after conversion
print("\nMissing TotalCharges values:")
print(df["TotalCharges"].isnull().sum())

# 4. Fill missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# 5. Check duplicate records
print("\nDuplicate records:", df.duplicated().sum())

# 6. Remove duplicate records if any
df = df.drop_duplicates()

# 7. Save the cleaned dataset
output_path = "data/processed/cleaned_customer_churn.csv"

df.to_csv(output_path, index=False)

# 8. Display final results
print("\nCLEANING COMPLETED!")
print("Final dataset shape:", df.shape)

print("\nUpdated data types:")
print(df.dtypes)

print("\nCleaned dataset saved at:", output_path)
