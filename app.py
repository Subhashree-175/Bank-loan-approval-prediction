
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
# PAGE CONFIGURATION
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

/* Main background */
.stApp {
    background-color: #F8FAFC;
    color: #1E293B;
}

/* Main headings */
h1, h2, h3 {
    color: #142D4E !important;
}

/* Normal text and labels */
p, label, span, div {
    color: #334155;
}

/* Sidebar */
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

/* Input fields */
.stSelectbox div[data-baseweb="select"],
.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
}

/* Buttons */
.stButton button {
    background-color: #2563EB;
    color: white !important;
    border-radius: 8px;
    border: none;
}

/* Success message */
div[data-testid="stAlert"] {
    border-radius: 10px;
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
        Loan Approval Prediction System |
        Built using Python, Scikit-learn & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
