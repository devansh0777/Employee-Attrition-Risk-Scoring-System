import streamlit as st
import pandas as pd
import joblib
import shap

st.set_page_config(page_title="Employee Attrition Risk Scoring", layout="wide")
st.title("🔍 Employee Attrition Risk Scoring System")
st.markdown("Predict, explain, and act on employee attrition risk.")

@st.cache_resource
def load_artifacts():
    lr = joblib.load("Artifacts/LogisticRegression.pkl")
    ss = joblib.load("Artifacts/StandardScaler.pkl")
    ohe = joblib.load("Artifacts/OneHotEncoder.pkl")
    threshold = joblib.load("Artifacts/threshold.pkl")
    X_background = joblib.load("Artifacts/X_train.pkl")
    return lr, ss, ohe, threshold, X_background
lr, ss, ohe, threshold, X_background = load_artifacts()
st.sidebar.header("🧑 Employee Details")
age = st.sidebar.number_input("Age", 18, 60, 35)
monthly_income = st.sidebar.number_input("Monthly Income", 1000, 20000, 4500)
distance = st.sidebar.slider("Distance From Home", 1, 30, 10)
overtime = st.sidebar.selectbox("OverTime", ["Yes", "No"])
job_satisfaction = st.sidebar.slider("Job Satisfaction", 1, 4, 2)

new_employee = pd.DataFrame([{
    "Age": 45,
    "BusinessTravel": "Non-Travel",
    "Department": "Research & Development",
    "DistanceFromHome": 3,
    "Education": 4,
    "EducationField": "Life Sciences",
    "EnvironmentSatisfaction": 4,
    "Gender": "Male",
    "JobInvolvement": 4,
    "JobLevel": 3,
    "JobRole": "Research Scientist",
    "JobSatisfaction": 4,
    "MaritalStatus": "Married",
    "MonthlyIncome": 12000,
    "NumCompaniesWorked": 1,
    "OverTime": "No",
    "PercentSalaryHike": 18,
    "PerformanceRating": 4,
    "RelationshipSatisfaction": 4,
    "StockOptionLevel": 2,
    "TotalWorkingYears": 20,
    "TrainingTimesLastYear": 4,
    "WorkLifeBalance": 4,
    "YearsAtCompany": 12,
    "YearsInCurrentRole": 6,
    "YearsSinceLastPromotion": 2,
    "YearsWithCurrManager": 6
}])

# CATEGORICAL ENCODING
cat_cols=ohe.feature_names_in_
encoded=ohe.transform(new_employee[cat_cols])
encoded_df=pd.DataFrame(encoded,columns=ohe.get_feature_names_out(cat_cols),index=new_employee.index)

# NUMERICAL COLUMNS
num_cols=ss.feature_names_in_
for col in num_cols:
    if col not in new_employee.columns:
        new_employee[col]=0
new_employee[num_cols]=ss.transform(new_employee[num_cols])

X_new = pd.concat([new_employee[num_cols], encoded_df], axis=1)

prob=lr.predict_proba(X_new)[:,1][0]
risk_score = int(prob * 100)

if risk_score >= 60:
    risk = "HIGH"
elif risk_score >= 30:
    risk = "MEDIUM"
else:
    risk = "LOW"

st.subheader("📊 Prediction Results")
st.metric("Attrition Probability", f"{prob:.2f}")
st.metric("Risk Score", risk_score)
st.metric("Risk Level", risk)

explainer = shap.LinearExplainer(lr,X_background,feature_perturbation="interventional")
shap_values = explainer.shap_values(X_new)
st.subheader("🧠 Why this prediction?")

shap_df = pd.DataFrame({
    "Feature": X_new.columns,
    "Impact": shap_values[0]
})

shap_df["Absolute Impact"] = shap_df["Impact"].abs()
shap_df = shap_df.sort_values("Absolute Impact", ascending=False)

st.dataframe(shap_df.head(8))

if risk == "HIGH":
    st.error("🚨 High Risk Employee")
    st.write("- Salary review")
    st.write("- Reduce overtime")
    st.write("- Career growth discussion")
elif risk == "MEDIUM":
    st.warning("⚠️ Medium Risk Employee")
    st.write("- Engagement survey")
    st.write("- Training opportunities")
else:
    st.success("✅ Low Risk Employee")
    st.write("- No immediate action required")

st.info(
    "This employee shows strong retention indicators. "
    "Key factors such as compensation, work-life balance, and job stability "
    "are reducing attrition risk."
)