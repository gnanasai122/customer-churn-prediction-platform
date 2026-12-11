
import streamlit as st
import pandas as pd
import plotly.express as px

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# 2. PREMIUM DARK THEME
# ==========================================

st.markdown("""
<style>

:root {
    --bg: #0F172A;
    --surface: #1E293B;
    --surface-2: #273449;
    --border: #334155;

    --text: #F1F5F9;
    --text-muted: #94A3B8;

    --primary: #6366F1;
    --primary-hover: #818CF8;
    --accent: #22D3EE;

    --success: #10B981;
    --warning: #F59E0B;
    --danger: #EF4444;
}

/* Main background */

.stApp {
    background-color: #0F172A;
    color: #F1F5F9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Headings */

h1 {
    color: #F1F5F9 !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #F1F5F9 !important;
    font-weight: 700 !important;
}

/* Paragraphs and captions */

.stApp p {
    color: #CBD5E1;
}

.stCaption {
    color: #94A3B8 !important;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #1E293B;
    border-right: 1px solid #334155;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: #F1F5F9 !important;
}

/* KPI cards */

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #1E293B,
        #273449
    );

    border: 1px solid #334155;
    border-radius: 16px;
    padding: 22px 20px;

    box-shadow: 0 4px 20px rgba(0,0,0,0.18);

    transition: all 0.2s ease;
}

div[data-testid="stMetric"]:hover {
    border-color: #6366F1;
    transform: translateY(-3px);
}

div[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #22D3EE !important;
    font-weight: 800;
}

/* Select boxes */

div[data-baseweb="select"] > div {
    background-color: #273449;
    border-color: #334155;
    border-radius: 8px;
}

/* Download button */

.stDownloadButton button {
    background: linear-gradient(
        135deg,
        #6366F1,
        #8B5CF6
    );

    color: white;
    border: none;
    border-radius: 10px;

    padding: 0.7rem 1.4rem;
    font-weight: 700;

    transition: 0.2s ease;
}

.stDownloadButton button:hover {
    background: linear-gradient(
        135deg,
        #818CF8,
        #6366F1
    );

    color: white;
    border: none;
}

/* Data table */

div[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 12px;
    overflow: hidden;
}

/* Plotly chart containers */

div[data-testid="stPlotlyChart"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 10px;
}

/* Dividers */

hr {
    border-color: #334155;
}

/* Alerts */

div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Scrollbar */

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #0F172A;
}

::-webkit-scrollbar-thumb {
    background: #475569;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. PLOTLY CHART THEME
# ==========================================

px.defaults.template = "plotly_dark"

px.defaults.color_discrete_sequence = [
    "#6366F1",
    "#22D3EE",
    "#F472B6",
    "#FBBF24",
    "#34D399",
    "#A78BFA"
]


# ==========================================
# 4. LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    customers = pd.read_csv(
        "data/processed/cleaned_customer_churn.csv"
    )

    predictions = pd.read_csv(
        "reports/customer_churn_predictions.csv"
    )

    # Standardize customer ID column name

    customers = customers.rename(
        columns={"customerID": "CustomerID"}
    )

    # Combine original customer data and predictions

    customer_risk = customers.merge(
        predictions[
            [
                "CustomerID",
                "ActualChurn",
                "PredictedChurn",
                "ChurnProbability",
                "RiskLevel"
            ]
        ],
        on="CustomerID",
        how="inner"
    )

    return customers, customer_risk


df, risk_df = load_data()


# ==========================================
# 5. SIDEBAR
# ==========================================

st.sidebar.title("📊 Churn Intelligence")

st.sidebar.markdown("---")

st.sidebar.markdown("### Dashboard Filters")

contract_options = ["All"] + sorted(
    df["Contract"].dropna().unique().tolist()
)

internet_options = ["All"] + sorted(
    df["InternetService"].dropna().unique().tolist()
)

selected_contract = st.sidebar.selectbox(
    "Contract Type",
    contract_options
)

selected_internet = st.sidebar.selectbox(
    "Internet Service",
    internet_options
)

selected_risk = st.sidebar.selectbox(
    "Customer Risk Level",
    ["All", "High", "Medium", "Low"]
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    "### About This Project"
)

st.sidebar.caption(
    "Machine Learning powered customer "
    "retention and churn analytics."
)

st.sidebar.markdown(
    "**Built with:** Python, Pandas, "
    "Scikit-learn, Streamlit and Plotly"
)


# ==========================================
# 6. FILTER HISTORICAL DATA
# ==========================================

filtered_df = df.copy()

if selected_contract != "All":

    filtered_df = filtered_df[
        filtered_df["Contract"] == selected_contract
    ]

if selected_internet != "All":

    filtered_df = filtered_df[
        filtered_df["InternetService"] == selected_internet
    ]


# ==========================================
# 7. FILTER CUSTOMER RISK DATA
# ==========================================

filtered_risk = risk_df.copy()

if selected_contract != "All":

    filtered_risk = filtered_risk[
        filtered_risk["Contract"] == selected_contract
    ]

if selected_internet != "All":

    filtered_risk = filtered_risk[
        filtered_risk["InternetService"] == selected_internet
    ]

if selected_risk != "All":

    filtered_risk = filtered_risk[
        filtered_risk["RiskLevel"] == selected_risk
    ]


# ==========================================
# 8. DASHBOARD HEADER
# ==========================================

st.title("📊 Customer Churn Intelligence")

st.markdown(
    "Understand customer behavior. "
    "Predict churn. Improve retention."
)

st.caption(
    "BUSINESS INTELLIGENCE  /  CUSTOMER ANALYTICS  /  MACHINE LEARNING"
)

st.divider()


# ==========================================
# 9. BUSINESS KPI CARDS
# ==========================================

total_customers = len(filtered_df)

churned_customers = (
    filtered_df["Churn"] == "Yes"
).sum()

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0 else 0
)

high_risk_customers = (
    filtered_risk["RiskLevel"] == "High"
).sum()

st.subheader("Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "👥 Total Customers",
    f"{total_customers:,}"
)

col2.metric(
    "🚨 Churned Customers",
    f"{churned_customers:,}"
)

col3.metric(
    "📉 Churn Rate",
    f"{churn_rate:.2f}%"
)

col4.metric(
    "⚠️ High-Risk Customers",
    f"{high_risk_customers:,}"
)

st.divider()


# ==========================================
# 10. CUSTOMER CHURN ANALYSIS
# ==========================================

st.subheader("Customer Churn Analysis")

chart1, chart2 = st.columns(2)

with chart1:

    churn_counts = (
        filtered_df["Churn"]
        .value_counts()
        .rename_axis("Churn Status")
        .reset_index(name="Customers")
    )

    fig = px.pie(
        churn_counts,
        names="Churn Status",
        values="Customers",
        title="Customer Churn Distribution",
        hole=0.55,
        color="Churn Status",
        color_discrete_map={
            "Yes": "#EF4444",
            "No": "#22D3EE"
        }
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#F1F5F9",
        margin=dict(t=60, b=20, l=20, r=20)
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


with chart2:

    contract_data = (
        filtered_df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        contract_data,
        x="Contract",
        y="Churn Rate",
        title="Churn Rate by Contract Type",
        text_auto=".2f",
        color="Contract",
        color_discrete_sequence=[
            "#6366F1",
            "#22D3EE",
            "#A78BFA"
        ]
    )

    fig.update_layout(
        yaxis_title="Churn Rate (%)",
        xaxis_title="Contract Type",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#F1F5F9",
        showlegend=False,
        margin=dict(t=60, b=30, l=20, r=20)
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


# ==========================================
# 11. CUSTOMER BEHAVIOR INSIGHTS
# ==========================================

st.subheader("Customer Behavior Insights")

chart3, chart4 = st.columns(2)

with chart3:

    fig = px.histogram(
        filtered_df,
        x="tenure",
        color="Churn",
        nbins=25,
        title="Customer Tenure vs Churn",
        barmode="overlay",
        color_discrete_map={
            "Yes": "#EF4444",
            "No": "#22D3EE"
        }
    )

    fig.update_layout(
        xaxis_title="Tenure (Months)",
        yaxis_title="Number of Customers",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#F1F5F9",
        margin=dict(t=60, b=30, l=20, r=20)
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


with chart4:

    fig = px.box(
        filtered_df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        title="Monthly Charges vs Churn",
        color_discrete_map={
            "Yes": "#F472B6",
            "No": "#22D3EE"
        }
    )

    fig.update_layout(
        xaxis_title="Customer Churn",
        yaxis_title="Monthly Charges",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#F1F5F9",
        margin=dict(t=60, b=30, l=20, r=20)
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


st.divider()


# ==========================================
# 12. CUSTOMER RISK ANALYSIS
# ==========================================

st.subheader("Customer Churn Risk Analysis")

st.caption(
    "Risk predictions are based on the "
    "1,409 held-out test customers."
)

if not filtered_risk.empty:

    risk_counts = (
        filtered_risk["RiskLevel"]
        .value_counts()
        .reindex(
            ["High", "Medium", "Low"],
            fill_value=0
        )
        .rename_axis("Risk Level")
        .reset_index(name="Customers")
    )

    fig = px.bar(
        risk_counts,
        x="Risk Level",
        y="Customers",
        color="Risk Level",
        title="Customer Risk Distribution",
        text_auto=True,
        color_discrete_map={
            "High": "#EF4444",
            "Medium": "#F59E0B",
            "Low": "#10B981"
        }
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#F1F5F9",
        showlegend=False,
        margin=dict(t=60, b=30, l=20, r=20)
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    # Customer table

    st.markdown("### Customer Risk Details")

    display_df = filtered_risk[
        [
            "CustomerID",
            "Contract",
            "InternetService",
            "tenure",
            "MonthlyCharges",
            "ActualChurn",
            "PredictedChurn",
            "ChurnProbability",
            "RiskLevel"
        ]
    ].copy()

    display_df["ChurnProbability"] = (
        display_df["ChurnProbability"] * 100
    ).round(2)

    display_df = display_df.rename(
        columns={
            "ActualChurn": "Actual Churn",
            "PredictedChurn": "Predicted Churn",
            "ChurnProbability": "Churn Probability (%)",
            "RiskLevel": "Risk Level"
        }
    )

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True
    )

    # Download report

    csv = display_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Customer Report",
        data=csv,
        file_name="customer_churn_report.csv",
        mime="text/csv"
    )

else:

    st.info(
        "No customers match the selected filters."
    )


# ==========================================
# 13. BUSINESS RECOMMENDATIONS
# ==========================================

st.divider()

st.subheader("💡 Business Recommendations")

rec1, rec2 = st.columns(2)

with rec1:

    st.markdown("""
    **📋 Contract Retention**

    - Encourage month-to-month customers to choose longer contracts.
    - Provide loyalty benefits and renewal incentives.
    """)

    st.markdown("""
    **🛠️ Customer Support**

    - Improve onboarding for new customers.
    - Review technical support and service quality.
    """)

with rec2:

    st.markdown("""
    **🚨 Churn Prevention**

    - Prioritize customers with high predicted churn risk.
    - Consider personalized retention campaigns.
    """)

    st.markdown("""
    **💰 Customer Experience**

    - Review pricing and service feedback.
    - Improve customer engagement and satisfaction.
    """)


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "Customer Churn Intelligence Platform | "
    "Python • Pandas • Scikit-learn • Streamlit • Plotly"
)

st.caption(
    "Machine learning predictions are estimates, "
    "not guarantees of future customer behavior."
)
