import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# Load the trained Logistic Regression model
model = joblib.load("models/logistic_regression.pkl")

# Get the preprocessing and classifier steps
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Get Logistic Regression coefficients
coefficients = classifier.coef_[0]

# Create a DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

# Sort features by coefficient
importance_df = importance_df.sort_values(
    by="Coefficient",
    ascending=False
)

# Display strongest positive and negative factors
print("\nTOP 10 FEATURES ASSOCIATED WITH HIGHER CHURN:")
print(importance_df.head(10).to_string(index=False))

print("\nTOP 10 FEATURES ASSOCIATED WITH LOWER CHURN:")
print(importance_df.tail(10).sort_values(
    by="Coefficient"
).to_string(index=False))

# Save feature importance results
os.makedirs("reports/figures", exist_ok=True)

importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

# Select the strongest positive and negative factors
top_features = pd.concat([
    importance_df.head(10),
    importance_df.tail(10)
])

# Create visualization
plt.figure(figsize=(12, 8))

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"]
)

plt.axvline(x=0, linestyle="--")
plt.title("Customer Churn - Feature Importance")
plt.xlabel("Logistic Regression Coefficient")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    "reports/figures/feature_importance.png"
)

plt.show()

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
print("Results saved inside reports/ folder.")