
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load cleaned dataset
df = pd.read_csv(
    "data/processed/cleaned_customer_churn.csv"
)

print("Original dataset shape:", df.shape)

# 2. Remove customerID
# It is an identifier, not a useful customer behaviour feature.
df = df.drop(columns=["customerID"])

# 3. Convert target column into numbers
# Yes = 1 (customer left)
# No = 0 (customer stayed)
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# 4. Separate input features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

print("\nInput features shape:", X.shape)
print("Target shape:", y.shape)

# 5. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Save training and testing data
X_train.to_csv(
    "data/processed/X_train.csv",
    index=False
)

X_test.to_csv(
    "data/processed/X_test.csv",
    index=False
)

y_train.to_csv(
    "data/processed/y_train.csv",
    index=False
)

y_test.to_csv(
    "data/processed/y_test.csv",
    index=False
)

# 7. Display results
print("\nDATA PREPARATION COMPLETED!")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nSaved training and testing datasets successfully!")
