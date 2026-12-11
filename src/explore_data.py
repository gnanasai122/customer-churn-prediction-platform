
import pandas as pd

# 1. Load the dataset
file_path = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

# 2. Display first five rows
print("\nFIRST FIVE CUSTOMER RECORDS:")
print(df.head())

# 3. Display dataset information
print("\nDATASET INFORMATION:")
df.info()

# 4. Display number of rows and columns
print("\nDATASET SHAPE:")
print(df.shape)

# 5. Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# 6. Check customer churn distribution
print("\nCUSTOMER CHURN DISTRIBUTION:")
print(df["Churn"].value_counts())

# 7. Display statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())
