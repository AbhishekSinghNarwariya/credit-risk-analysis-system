# Libraries
from database import save_prediction, get_history
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import plotly.express as px
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter


# ---------------- PDF REPORT FUNCTION ---------------- #

def generate_pdf(

    limit_bal,
    age,
    prediction_result,
    default_probability

):

    pdf_file = "credit_risk_report.pdf"

    doc = SimpleDocTemplate(

        pdf_file,

        pagesize=letter

    )

    styles = getSampleStyleSheet()

    elements = []

    # Title
    elements.append(

        Paragraph(

            "Credit Risk Prediction Report",

            styles['Title']

        )

    )

    elements.append(Spacer(1, 20))

    # Customer Details
    elements.append(

        Paragraph(

            f"<b>Credit Limit:</b> {limit_bal}",

            styles['BodyText']

        )

    )

    elements.append(

        Paragraph(

            f"<b>Age:</b> {age}",

            styles['BodyText']

        )

    )

    elements.append(

        Paragraph(

            f"<b>Prediction:</b> {prediction_result}",

            styles['BodyText']

        )

    )

    elements.append(

        Paragraph(

            f"<b>Default Probability:</b> {default_probability}%",

            styles['BodyText']

        )

    )

    elements.append(Spacer(1, 20))

    # Final Remark
    elements.append(

        Paragraph(

            "Generated using AI Credit Risk Analytics System.",

            styles['Italic']

        )

    )

    doc.build(elements)

    return pdf_file


# Login session setup
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False


# Page setup
st.set_page_config(
    page_title="Credit Risk System",
    page_icon="💳",
    layout="wide"
)


# Login page
if not st.session_state.logged_in:

    st.title("🏦 Secure Banking Login")

    username = st.text_input("Username")

    password = st.text_input(
        "Password",
        type="password"
    )

    if st.button("Login"):

        # Simple authentication
        if username == "admin" and password == "admin123":

            st.session_state.logged_in = True

            st.success("✅ Login Successful")

            st.rerun()

        else:
            st.error("❌ Invalid Username or Password")

    st.stop()
    

# Custom UI styling
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1, h2, h3, h4 {
    color: white;
}

.stButton>button {
    background-color: #00B386;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    border: none;
}

.stButton>button:hover {
    background-color: #009973;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #161A23;
}

.metric-box {
    background-color: #1E2330;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    color: white;
    box-shadow: 2px 2px 10px rgba(0,0,0,0.3);
}

</style>
""", unsafe_allow_html=True)



# Load trained model
model = pickle.load(open("model.pkl", "rb"))


# Main heading
st.markdown("""
# 💳 Credit Card Default Prediction System

### AI-Powered Banking Risk Analysis Dashboard
""")

# Info message
st.info("Enter customer financial details from the sidebar and click Predict Risk.")

# Top dashboard cards
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-box">
        <h3>Model Accuracy</h3>
        <h2>81.7%</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-box">
        <h3>Dataset Size</h3>
        <h2>30,000</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-box">
        <h3>ML Algorithm</h3>
        <h2>XGBoost</h2>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# Sidebar inputs
st.sidebar.header("Enter Customer Details")

# Basic details
LIMIT_BAL = st.sidebar.number_input(
    "Credit Limit (LIMIT_BAL)",
    0,
    1000000,
    200000
)

SEX = st.sidebar.selectbox(
    "Gender",
    [1, 2],
    format_func=lambda x: "Male" if x == 1 else "Female"
)

EDUCATION = st.sidebar.selectbox(
    "Education",
    [1, 2, 3, 4],
    format_func=lambda x: {
        1: "Graduate School",
        2: "University",
        3: "High School",
        4: "Others"
    }[x]
)

MARRIAGE = st.sidebar.selectbox(
    "Marital Status",
    [1, 2, 3],
    format_func=lambda x: {
        1: "Married",
        2: "Single",
        3: "Others"
    }[x]
)

AGE = st.sidebar.slider("Age", 18, 80, 30)

# Repayment history
st.sidebar.subheader("Repayment History")

PAY_0 = st.sidebar.slider("PAY_0", -2, 8, 0)
PAY_2 = st.sidebar.slider("PAY_2", -2, 8, 0)
PAY_3 = st.sidebar.slider("PAY_3", -2, 8, 0)
PAY_4 = st.sidebar.slider("PAY_4", -2, 8, 0)
PAY_5 = st.sidebar.slider("PAY_5", -2, 8, 0)
PAY_6 = st.sidebar.slider("PAY_6", -2, 8, 0)

# Bill amounts
st.sidebar.subheader("Bill Amounts")

BILL_AMT1 = st.sidebar.number_input("BILL_AMT1", 0, 1000000, 5000)
BILL_AMT2 = st.sidebar.number_input("BILL_AMT2", 0, 1000000, 5000)
BILL_AMT3 = st.sidebar.number_input("BILL_AMT3", 0, 1000000, 5000)
BILL_AMT4 = st.sidebar.number_input("BILL_AMT4", 0, 1000000, 5000)
BILL_AMT5 = st.sidebar.number_input("BILL_AMT5", 0, 1000000, 5000)
BILL_AMT6 = st.sidebar.number_input("BILL_AMT6", 0, 1000000, 5000)

# Previous payments
st.sidebar.subheader("Previous Payments")

PAY_AMT1 = st.sidebar.number_input("PAY_AMT1", 0, 1000000, 1000)
PAY_AMT2 = st.sidebar.number_input("PAY_AMT2", 0, 1000000, 1000)
PAY_AMT3 = st.sidebar.number_input("PAY_AMT3", 0, 1000000, 1000)
PAY_AMT4 = st.sidebar.number_input("PAY_AMT4", 0, 1000000, 1000)
PAY_AMT5 = st.sidebar.number_input("PAY_AMT5", 0, 1000000, 1000)
PAY_AMT6 = st.sidebar.number_input("PAY_AMT6", 0, 1000000, 1000)

# Model input data
input_data = np.array([[
    LIMIT_BAL,
    SEX,
    EDUCATION,
    MARRIAGE,
    AGE,
    PAY_0,
    PAY_2,
    PAY_3,
    PAY_4,
    PAY_5,
    PAY_6,
    BILL_AMT1,
    BILL_AMT2,
    BILL_AMT3,
    BILL_AMT4,
    BILL_AMT5,
    BILL_AMT6,
    PAY_AMT1,
    PAY_AMT2,
    PAY_AMT3,
    PAY_AMT4,
    PAY_AMT5,
    PAY_AMT6
]])


# Feature names
feature_names = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6"
]

# Prediction section
if st.button("🔍 Predict Risk"):

    # Model prediction
    probability = model.predict_proba(input_data)

    risk_score = probability[0][1]

    # Custom banking threshold
    prediction = [1 if risk_score > 0.35 else 0]

    st.markdown("---")

    st.markdown("## 📊 Prediction Analysis")

    col1, col2 = st.columns(2)

    with col1:

        # Risk result
        if prediction[0] == 1:
            st.error("⚠️ HIGH RISK CUSTOMER")

        else:
            st.success("✅ LOW RISK CUSTOMER")

    with col2:

        # Probability scores
        st.metric(
            label="Default Probability",
            value=f"{probability[0][1]*100:.2f}%"
        )

        st.metric(
            label="Non-Default Probability",
            value=f"{probability[0][0]*100:.2f}%"
        )

    # Risk progress bar
    st.markdown("### Credit Risk Probability")

    st.progress(float(probability[0][1]))

    # ---------------- GENERATE PDF ---------------- #

    prediction_result = (

        "High Risk"

        if prediction[0] == 1

        else "Low Risk"

    )

    pdf_file = generate_pdf(

        LIMIT_BAL,

        AGE,

        prediction_result,

        float(round(probability[0][1] * 100, 2))

    )

    # ---------------- PDF DOWNLOAD BUTTON ---------------- #

    with open(pdf_file, "rb") as pdf:
    
        st.download_button(
        
            label="📄 Download Prediction Report",
    
            data=pdf,
    
            file_name="credit_risk_report.pdf",
    
            mime="application/pdf"
    
        )

    # Save prediction history
    history_data = pd.DataFrame({
        "LIMIT_BAL": [LIMIT_BAL],
        "AGE": [AGE],
        "Prediction": [
            "High Risk"
            if prediction[0] == 1
            else "Low Risk"
        ],
        "Default Probability": [
            float(round(probability[0][1] * 100, 2))
        ]
    })

    save_prediction(

        LIMIT_BAL,

        AGE,

        "High Risk"
        if prediction[0] == 1
        else "Low Risk",

        float(round(probability[0][1] * 100, 2))

    )

    st.success("✅ Prediction saved successfully!")

    # Show prediction history
    st.markdown("## 📜 Prediction History")

    try:

        history = get_history()

        history_df = pd.DataFrame(
        
            history,
    
            columns=[
                "ID",
                "LIMIT_BAL",
                "AGE",
                "Prediction",
                "Default Probability"
            ]
        )
    
        st.dataframe(history_df)

    except:
        st.warning("No prediction history found.")

    
    # Feature importance section
    st.markdown("## 🧠 AI Feature Importance")

    importance = model.feature_importances_

    feature_importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    feature_importance_df = feature_importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    # Importance table
    st.dataframe(feature_importance_df)

    # Importance graph
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        feature_importance_df["Feature"],
        feature_importance_df["Importance"]
    )

    ax.invert_yaxis()

    plt.xlabel("Importance Score")

    plt.ylabel("Features")

    plt.title("Feature Importance")

    st.pyplot(fig)


# ---------------- ANALYTICS DASHBOARD ---------------- #

st.markdown("## 📊 Analytics Dashboard")

# Fetch database history
history = get_history()

# Convert to dataframe
dashboard_df = pd.DataFrame(

    history,

    columns=[
        "ID",
        "LIMIT_BAL",
        "AGE",
        "Prediction",
        "Default Probability"
    ]
)

# Convert probability column to numeric
dashboard_df["Default Probability"] = pd.to_numeric(

    dashboard_df["Default Probability"],

    errors="coerce"

)

# KPI Metrics
total_predictions = len(dashboard_df)

high_risk = len(
    dashboard_df[
        dashboard_df["Prediction"] == "High Risk"
    ]
)

low_risk = len(
    dashboard_df[
        dashboard_df["Prediction"] == "Low Risk"
    ]
)

avg_probability = round(

    dashboard_df[
        "Default Probability"
    ].mean(),

    2

) if total_predictions > 0 else 0


# KPI Cards
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Predictions",
    total_predictions
)

col2.metric(
    "High Risk",
    high_risk
)

col3.metric(
    "Low Risk",
    low_risk
)

col4.metric(
    "Avg Default %",
    avg_probability
)

# ---------------- PIE CHART ---------------- #

fig1 = px.pie(

    dashboard_df,

    names="Prediction",

    title="Risk Distribution"

)

st.plotly_chart(
    fig1,
    use_container_width=True
)


# ---------------- BAR CHART ---------------- #

fig2 = px.histogram(

    dashboard_df,

    x="AGE",

    color="Prediction",

    title="Customer Age Distribution"

)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# ---------------- PROBABILITY DISTRIBUTION ---------------- #

fig3 = px.histogram(

    dashboard_df,

    x="Default Probability",

    nbins=20,

    title="Default Probability Distribution"

)

st.plotly_chart(
    fig3,
    use_container_width=True
)


# Footer
st.markdown("---")
st.caption("Developed using Streamlit + Machine Learning")