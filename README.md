# 🏦 Bank Loan Approval Prediction

### Machine Learning Based Loan Eligibility Assessment

A machine learning web application that predicts whether a loan application is likely to be approved or rejected based on applicant information. The system uses a **Random Forest Classifier** with hyperparameter optimization through **GridSearchCV** and provides predictions through an interactive Streamlit interface.

🔗 **Live Application:**  
https://bank-loan-approval-prediction-hx6rfqgmgcdk5zpsqfybqf.streamlit.app/

---

## 📌 Project Overview

Loan approval is an important process in the banking sector. Financial institutions evaluate several factors, such as applicant income, credit history, education, marital status and loan amount, before making lending decisions.

This project uses machine learning to analyze applicant information and predict the likelihood of loan approval.

The application allows users to enter applicant details and receive:

- Predicted loan approval or rejection.
- Approval probability.
- Rejection probability.
- Applicant information summary.

---

## 🎯 Objectives

- Develop a machine learning model for loan approval prediction.
- Analyze applicant financial and personal information.
- Apply data preprocessing techniques to handle missing values and categorical variables.
- Train a Random Forest classification model.
- Improve model performance using GridSearchCV.
- Develop an interactive web application using Streamlit.
- Deploy the application online for easy accessibility.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and model evaluation |
| Random Forest | Classification algorithm |
| GridSearchCV | Hyperparameter optimization |
| Joblib | Saving and loading the trained model |
| Streamlit | Web application development |
| GitHub | Source code management |
| Streamlit Community Cloud | Application deployment |

---

## 📊 Dataset Description

The project uses a loan prediction dataset containing applicant information.

### Features Used

| Feature | Description |
|---|---|
| Loan_ID | Unique loan application identifier |
| Gender | Applicant's gender |
| Married | Marital status |
| Dependents | Number of dependents |
| Education | Graduate or Not Graduate |
| Self_Employed | Employment status |
| ApplicantIncome | Applicant's income |
| CoapplicantIncome | Co-applicant's income |
| LoanAmount | Requested loan amount |
| Loan_Amount_Term | Loan repayment period |
| Credit_History | Applicant's credit history |
| Property_Area | Urban, Semiurban or Rural |

**Target Variable:** `Loan_Status`

- Y – Loan Approved
- N – Loan Rejected

---

## ⚙️ Project Workflow

The project follows these major steps:

1. **Data Collection:** Load the loan prediction dataset.
2. **Data Preprocessing:** Handle missing values and prepare the dataset.
3. **Feature Encoding:** Convert categorical variables into numerical representations using OneHotEncoder.
4. **Data Splitting:** Divide the dataset into training and testing sets using an 80:20 ratio.
5. **Model Training:** Train a Random Forest Classifier.
6. **Hyperparameter Tuning:** Use GridSearchCV to identify suitable model parameters.
7. **Model Evaluation:** Evaluate performance using accuracy, precision, recall and F1-score.
8. **Model Saving:** Save the trained model using Joblib.
9. **Web Application:** Build an interactive interface using Streamlit.
10. **Deployment:** Deploy the application using Streamlit Community Cloud.

---

## 🤖 Machine Learning Algorithm

### Random Forest Classifier

Random Forest is a supervised ensemble learning algorithm that combines multiple decision trees to perform classification.

Each decision tree makes a prediction, and the final prediction is determined through majority voting.

**Why Random Forest?**

- Handles both numerical and categorical features after preprocessing.
- Reduces overfitting compared with a single decision tree.
- Works well for classification problems.
- Can capture complex relationships between input features.

### Hyperparameter Optimization – GridSearchCV

GridSearchCV was used to identify suitable hyperparameters for the Random Forest model.

Selected parameters:

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | 15 |
| min_samples_split | 10 |
| min_samples_leaf | 1 |
| class_weight | balanced_subsample |
| cv | 3 |
| Scoring | f1_macro |

---

## 📈 Model Performance

The optimized Random Forest model achieved the following performance on the test dataset:

**Accuracy: 84.55%**

| Evaluation Metric | Rejected (0) | Approved (1) |
|---|---:|---:|
| Precision | 0.88 | 0.84 |
| Recall | 0.58 | 0.96 |
| F1-Score | 0.70 | 0.90 |

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Classification Report

---

## 🖥️ Web Application Features

The Streamlit application provides an easy-to-use interface for loan eligibility prediction.

### Applicant Information

Users can enter:

- Gender
- Marital Status
- Number of Dependents
- Education
- Self-Employment Status
- Applicant Income
- Co-applicant Income
- Loan Amount
- Loan Term
- Credit History
- Property Area

### Prediction Results

After submitting the applicant information, the application displays:

- Loan approval prediction.
- Approval probability.
- Rejection probability.
- Applicant details.

---

## 🚀 Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/subhashree-175/bank-loan-approval-prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd bank-loan-approval-prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

---

## 📁 Project Structure

```text
bank-loan-approval-prediction/
│
├── app.py
├── loan_approval_model(1).pkl
├── requirements.txt
├── README.md
│
└── .gitignore
```

---

## 🔮 Future Scope

The project can be improved further by:

- Exploring additional machine learning algorithms such as XGBoost and Logistic Regression.
- Increasing the size and diversity of the training dataset.
- Improving prediction performance through feature engineering.
- Adding explainable AI techniques to understand model predictions.
- Developing a database to store loan applications.
- Adding user authentication and application history.
- Improving the user interface and mobile responsiveness.

---

## ⚠️ Disclaimer

This application is developed for educational and demonstration purposes. Its predictions are estimates generated by a machine learning model and should not be considered actual bank approval or rejection decisions.

---

## 👩‍💻 Author

**Subhashree Priyadarshini**

B.Tech – Information Technology  
Odisha University of Technology and Research (OUTR), Bhubaneswar

---

## ⭐ Acknowledgements

- Scikit-learn documentation
- Streamlit documentation
- Python community
- Loan prediction dataset contributors

---

**If you find this project useful, consider giving the repository a ⭐!**
