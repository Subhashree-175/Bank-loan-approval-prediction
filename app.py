
import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "Bankapproval.pkl")

# -------------------------------
# PAGE CONFIGURATIONhttps://github.com/Subhashree-175/Bank-loan-approval-prediction/edit/main/app.py
# -------------------------------
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------
st.markdown("""
<style>

/* ==============================
   MAIN APP BACKGROUND
================================= */

.stApp {
    background-color: #F8FAFC;
    color: #000000;
}

/* Main headings */
h1, h2, h3, h4 {
    color: #142D4E !important;
    font-weight: 700;
}

/* Normal text */
p, label {
    color: #000000 !important;
}

/* ==============================
   SIDEBAR
================================= */

[data-testid="stSidebar"] {
    background-color: #142D4E;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #FFFFFF !important;
}

/* ==============================
   SELECTBOX / DROPDOWN
================================= */


/* Main dropdown box */
div[data-baseweb="select"] {
    background-color: #FFFFFF !important;
    border-radius: 8px !important;
}

/* Dropdown control */
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border: 1px solid #CBD5E1 !important;
}

/* Selected value */
div[data-baseweb="select"] span {
    color: #000000 !important;
    background-color: transparent !important;
}

/* Dropdown arrow */
div[data-baseweb="select"] svg {
    fill: #000000 !important;
    color: #000000 !important;
}

/* Dropdown popup */
div[data-baseweb="popover"] {
    background-color: #FFFFFF !important;
}

/* Dropdown options */
div[role="listbox"],
div[role="option"] {
    background-color: #FFFFFF !important;
    color: #000000 !important;
}

/* Hover option */
div[role="option"]:hover {
    background-color: #E2E8F0 !important;
    color: #000000 !important;
}

/* Selected dropdown option */
div[aria-selected="true"] {
    background-color: #DBEAFE !important;
    color: #000000 !important;
}

/* Dropdown labels */
.stSelectbox label {
    color: #000000 !important;
}

/* ==============================
   NUMBER INPUT
================================= */

.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
}

/* Number input buttons */
.stNumberInput button {
    background-color: #FFFFFF !important;
    color: #000000 !important;
}

/* Input labels */
.stSelectbox label,
.stNumberInput label {
    color: #000000 !important;
    font-weight: 500;
}

/* ==============================
   BUTTONS
================================= */

.stButton button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 22px !important;
    font-weight: 600 !important;
}

.stButton button:hover {
    background-color: #1D4ED8 !important;
    color: #FFFFFF !important;
}

/* ==============================
   SUCCESS MESSAGE
================================= */

[data-testid="stAlert"] {
    background-color: #DCFCE7 !important;
    border: 1px solid #000000 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p {
    color: #FFFFFF !important;
}

/* ==============================
   EXPANDER
================================= */

[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] summary {
    color: #000000 !important;
}

/* ==============================
   TABLE
================================= */

[data-testid="stTable"] {
    background-color: #FFFFFF !important;
    color: #000000 !important;
}

/* ==============================
   PROGRESS BAR
================================= */

.stProgress > div > div > div {
    background-color: #2563EB !important;
}

/* ==============================
   DIVIDER
================================= */

hr {
    border-color: #CBD5E1 !important;
}

</style>
""", unsafe_allow_html=True)
# -------------------------------
# HEADER
# -------------------------------
st.markdown(
    '<p class="main-title">🏦 Loan Approval Prediction</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Intelligent Loan Eligibility Prediction Using Random Forest</p>',
    unsafe_allow_html=True
)

st.divider()

# -------------------------------
# SIDEBAR
# -------------------------------
with st.sidebar:
    st.title("🏦 Loan Predictor")

    st.write("Machine Learning Based Loan Assessment")

    st.divider()

    st.subheader("About Project")

    st.write("""
    This application uses a trained
    Random Forest Classifier to predict
    loan approval based on applicant
    information.
    """)

    st.divider()

    st.caption("Model: Random Forest")
    st.caption("Optimization: GridSearchCV")
    st.caption("Accuracy: 84.55%")

# -------------------------------
# APPLICANT FORM
# -------------------------------
st.subheader("👤 Applicant Information")

col1, col2, col3 = st.columns(3)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    married = st.selectbox(
        "Marital Status",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Number of Dependents",
        ["0", "1", "2", "3+"]
    )

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

with col2:

    self_employed = st.selectbox(
        "Self Employed",
        ["No", "Yes"]
    )

    applicant_income = st.number_input(
        "Applicant Income",
        min_value=0,
        value=5000
    )

    coapplicant_income = st.number_input(
        "Coapplicant Income",
        min_value=0,
        value=2000
    )

    loan_amount = st.number_input(
        "Loan Amount (Thousands)",
        min_value=0,
        value=150
    )

with col3:

    loan_term = st.selectbox(
        "Loan Term (Months)",
        [360, 180, 120, 60, 240]
    )

    credit_history = st.selectbox(
        "Credit History",
        [1, 0],
        format_func=lambda x: "Good (1)" if x == 1 else "Poor (0)"
    )

    property_area = st.selectbox(
        "Property Area",
        ["Urban", "Semiurban", "Rural"]
    )

st.divider()

# -------------------------------
# PREDICTION
# -------------------------------
st.subheader("🔍 Loan Prediction")

if st.button("Predict Loan Status"):

    new_applicant = pd.DataFrame({

        'Loan_ID': ['LP001999'],
        'Gender': [gender],
        'Married': [married],
        'Dependents': [dependents],
        'Education': [education],
        'Self_Employed': [self_employed],
        'ApplicantIncome': [applicant_income],
        'CoapplicantIncome': [coapplicant_income],
        'LoanAmount': [loan_amount],
        'Loan_Amount_Term': [loan_term],
        'Credit_History': [credit_history],
        'Property_Area': [property_area]

    })

    # Model prediction
    prediction = model.predict(new_applicant)

    probability = model.predict_proba(new_applicant)

    approval_probability = probability[0][1] * 100
    rejection_probability = probability[0][0] * 100

    st.divider()

    st.subheader("📊 Prediction Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.metric(
            "Approval Probability",
            f"{approval_probability:.2f}%"
        )

    with result_col2:

        st.metric(
            "Rejection Probability",
            f"{rejection_probability:.2f}%"
        )

    if prediction[0] == 1:

        st.success("🎉 Loan is predicted to be APPROVED!")

    else:

        st.error("❌ Loan is predicted to be REJECTED!")

    # Probability visualization
    st.write("### Prediction Probability")

    st.progress(int(approval_probability))

    st.caption(
        "Approval probability is the model's estimated probability, "
        "not a guarantee of actual bank approval."
    )

    # Applicant details
    with st.expander("View Applicant Details"):

       st.table(
        new_applicant.drop(columns=['Loan_ID'])
    )
# -------------------------------
# FOOTER
# -------------------------------
st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748b;">
        Loan Approval Prediction System 
        
    </div>
    """,
    unsafe_allow_html=True
)
