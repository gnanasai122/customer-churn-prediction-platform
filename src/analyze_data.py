
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Load cleaned dataset
df = pd.read_csv(
    "data/processed/cleaned_customer_churn.csv"
)

# 2. Create a folder to save charts
os.makedirs("reports/figures", exist_ok=True)

sns.set_theme(style="whitegrid")

# 3. Calculate churn percentage
churn_percentage = (
    df["Churn"].value_counts(normalize=True) * 100
)

print("\nCUSTOMER CHURN PERCENTAGE:")
print(churn_percentage)

# 4. Churn by contract type
contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print("\nCHURN BY CONTRACT TYPE:")
print(contract_churn)

# 5. Churn by customer tenure
tenure_churn = df.groupby("Churn")["tenure"].mean()

print("\nAVERAGE TENURE BY CHURN:")
print(tenure_churn)

# 6. Average monthly charges by churn
charges_churn = df.groupby("Churn")["MonthlyCharges"].mean()

print("\nAVERAGE MONTHLY CHARGES BY CHURN:")
print(charges_churn)

# CHART 1: Overall churn distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Churn")
plt.ylabel("Number of Customers")

plt.savefig("reports/figures/churn_distribution.png")
plt.show()

# CHART 2: Churn by contract type
contract_churn.plot(
    kind="bar",
    stacked=True,
    figsize=(8, 5)
)

plt.title("Churn Percentage by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Percentage of Customers")
plt.legend(title="Churn")

plt.tight_layout()
plt.savefig("reports/figures/churn_by_contract.png")
plt.show()

# CHART 3: Customer tenure distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    multiple="stack",
    bins=20
)

plt.title("Customer Tenure vs Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.savefig("reports/figures/tenure_vs_churn.png")
plt.show()

# CHART 4: Monthly charges vs churn
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Monthly Charges")

plt.savefig("reports/figures/monthly_charges_vs_churn.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Charts saved inside reports/figures/")
