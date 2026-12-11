
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split

# 1. Load the original cleaned dataset
df = pd.read_csv("data/processed/cleaned_customer_churn.csv")

# Preserve customer IDs for the final report
customer_ids = df["customerID"]

# Prepare input features and target
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"Yes": 1, "No": 0})

# 2. Recreate the same test split used during training
X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
    X,
    y,
    customer_ids,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Load the trained Logistic Regression model
model = joblib.load("models/logistic_regression.pkl")

# 4. Predict churn and calculate churn probabilities
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# 5. Create customer prediction report
results = pd.DataFrame({
    "CustomerID": ids_test.values,
    "ActualChurn": y_test.values,
    "PredictedChurn": predictions,
    "ChurnProbability": probabilities
})

# 6. Assign customer risk categories
def assign_risk(probability):
    if probability >= 0.70:
        return "High"
    elif probability >= 0.40:
        return "Medium"
    else:
        return "Low"

results["RiskLevel"] = results["ChurnProbability"].apply(assign_risk)

# 7. Sort customers by highest churn probability
results = results.sort_values(
    by="ChurnProbability",
    ascending=False
)

# 8. Save the report
os.makedirs("reports", exist_ok=True)

results.to_csv(
    "reports/customer_churn_predictions.csv",
    index=False
)

# 9. Display summary
print("\nCUSTOMER CHURN PREDICTION SUMMARY")
print("---------------------------------")

print("Total customers analyzed:", len(results))

print("\nRisk level distribution:")
print(results["RiskLevel"].value_counts())

print("\nTop 10 high-risk customers:")
print(results.head(10).to_string(index=False))

print("\nPREDICTION COMPLETED SUCCESSFULLY!")
print("Report saved at: reports/customer_churn_predictions.csv")
