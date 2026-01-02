import streamlit as st
import pandas as pd
import pickle

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="centered"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
with open("churn_prediction_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 About Project", "🔍 Churn Prediction"]
)

# ==================================================
# PAGE 1: ABOUT PROJECT
# ==================================================
if page == "🏠 About Project":

    st.title("📊 Customer Churn Prediction System")

    st.markdown("""
    ### 🔍 What is Customer Churn?
    Customer churn refers to customers who stop using a company’s service.
    Predicting churn helps businesses **retain customers**, **reduce revenue loss**,
    and **plan proactive retention strategies**.
    """)

    st.markdown("""
    ### 🚀 What does this application do?
    This web application uses a **Machine Learning model** trained on real telecom
    customer data to:
    - Analyze customer behavior
    - Predict whether a customer is likely to **churn or stay**
    - Provide a **churn probability score**
    """)

    st.markdown("""
    ### 🧠 How does the model work?
    - Built using **Logistic Regression**
    - Trained with engineered features such as tenure, charges, contract type, and services
    - Optimized for **recall and ROC-AUC**, which are critical for churn problems
    """)

    st.markdown("---")

    st.subheader("📝 Input Explanation")

    st.markdown("""
    **The following inputs are required to make a prediction:**

    - **Tenure (Months)**  
      How long the customer has been with the company.  
      👉 Longer tenure usually means **lower churn risk**.

    - **Monthly Charges**  
      The amount the customer pays per month.  
      👉 Higher charges often increase **churn probability**.

    - **Contract Type**  
      The type of subscription contract:
      - Month-to-month
      - One year
      - Two year  
      👉 Month-to-month customers churn the most.

    - **Internet Service**  
      Type of internet service used by the customer.  
      👉 Fiber optic users generally show higher churn.

    - **Household Type**  
      Indicates customer stability:
      - Single
      - Couple
      - Family
      - DependentOnly  
      👉 Families and couples churn less.
    """)

    st.markdown("---")

    st.success("✅ This application is built using Python, Machine Learning, Streamlit, and deployed via GitHub.")

# ==================================================
# PAGE 2: CHURN PREDICTION
# ==================================================
if page == "🔍 Churn Prediction":

    st.title("📉 Customer Churn Prediction")
    st.write("Enter customer details to predict churn risk.")

    st.markdown("---")

    # ---------------- USER INPUTS ----------------
    tenure = st.slider("Tenure (in months)", 0, 72, 12)

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=50.0,
        step=1.0
    )

    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    household_type = st.selectbox(
        "Household Type",
        ["Single", "Couple", "Family", "DependentOnly"]
    )

    # ---------------- FEATURE ENGINEERING ----------------
    total_charges = tenure * monthly_charges

    if tenure <= 12:
        tenure_group = "New"
    elif tenure <= 24:
        tenure_group = "Early"
    elif tenure <= 48:
        tenure_group = "Mid"
    else:
        tenure_group = "LongTerm"

    active_services = 2
    has_phone = 1
    senior_citizen = 0

    # ---------------- PREDICTION ----------------
    if st.button("🔍 Predict Churn"):
        input_df = pd.DataFrame([{
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Contract": contract,
            "InternetService": internet_service,
            "HouseholdType": household_type,
            "TenureGroup": tenure_group,
            "ActiveServicesCount": active_services,
            "HasPhone": has_phone,
            "SeniorCitizen": senior_citizen
        }])

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        st.markdown("---")

        if prediction == 1:
            st.error(
                f"⚠️ **Customer is likely to CHURN**\n\n"
                f"**Churn Probability:** {probability:.2f}"
            )
        else:
            st.success(
                f"✅ **Customer is NOT likely to churn**\n\n"
                f"**Churn Probability:** {probability:.2f}"
            )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.caption("📊 Machine Learning powered Customer Churn Prediction App")
