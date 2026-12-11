# Customer Churn Prediction & Business Intelligence Platform

An end-to-end Machine Learning and Business Intelligence project that analyzes customer behavior, predicts customer churn, identifies high-risk customers, and presents actionable insights through an interactive Streamlit dashboard.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. This project uses historical telecom customer data to identify patterns associated with customer churn and predict which customers are more likely to leave.

The platform combines data analysis, machine learning, and interactive visualization to help businesses understand customer behavior and make data-driven retention decisions.

## Key Features

- Customer data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Customer churn prediction using Machine Learning
- Logistic Regression and Random Forest model comparison
- Customer churn probability calculation
- Low, Medium, and High customer risk classification
- Interactive Streamlit dashboard
- KPI cards and interactive charts
- Contract, internet service, and risk-level filters
- Customer risk analysis and CSV report download
- Business recommendations based on analytical findings

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas, NumPy | Data processing |
| Matplotlib, Seaborn | Exploratory analysis |
| Scikit-learn | Machine Learning |
| Plotly | Interactive charts |
| Streamlit | Dashboard development |
| Joblib | Model serialization |
| Git & GitHub | Version control |

## Machine Learning Models

Two classification algorithms were implemented and evaluated.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 73.81% | 75.59% |
| Precision | 50.43% | 52.96% |
| Recall | 78.34% | 71.66% |
| F1 Score | 61.36% | 60.91% |

Logistic Regression was selected as the initial churn prediction model because it achieved higher recall, helping identify more customers who actually churned in the evaluation set.

These are baseline evaluation results, not a guarantee of performance on future customers.

## Dataset

IBM Telco Customer Churn dataset (7,043 customer records and 21 columns).

The dataset contains information about customer demographics, subscribed services, contract types, tenure, monthly charges, total charges, and churn status.

Dataset source: [IBM Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Project Structure

```text
customer-churn-platform/
├── data/
│   ├── raw/
│   └── processed/
├── dashboard/
│   └── app.py
├── models/
├── reports/
│   └── figures/
├── src/
│   ├── explore_data.py
│   ├── clean_data.py
│   ├── analyze_data.py
│   ├── prepare_data.py
│   ├── train_model.py
│   ├── feature_importance.py
│   └── predict_customers.py
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd customer-churn-platform
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install pandas numpy scikit-learn streamlit plotly matplotlib seaborn joblib
```

### 5. Add the dataset

Download the IBM Telco Customer Churn dataset from the source above and place the CSV file inside:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### 6. Run the dashboard

```bash
streamlit run dashboard/app.py
```

Open the local URL displayed in your terminal.

## Business Insights

Some important patterns identified during analysis:

- Overall customer churn rate: approximately 26.54%.
- Month-to-month contracts have a higher churn rate than longer contracts.
- Customers who churned had lower average tenure.
- Customers who churned had higher average monthly charges.
- Contract type, tenure, and internet service are useful predictive signals.

These patterns are associations in the dataset and do not establish causation.

## Future Improvements

- Deploy the dashboard to a cloud platform.
- Integrate AWS services for cloud-based hosting.
- Add automated model retraining.
- Improve model evaluation using cross-validation and a separate final test set.
- Add customer retention strategy simulations.

## Author

Developed as a Machine Learning and Business Intelligence portfolio project.

**Project Domain:** Data Analytics | Machine Learning | Business Intelligence
