import pandas as pd
import joblib
import shap
lr=joblib.load("/Users/devansh/Employee_Attrition_Prediction/Artifacts/LogisticRegression.pkl")
ss=joblib.load("../Artifacts/StandardScaler.pkl")
ohe=joblib.load("../Artifacts/OneHotEncoder.pkl")
shap_df=joblib.load("../Artifacts/shap_df.pkl")

new_employee=pd.DataFrame([{
    "Age": 35,
    "BusinessTravel": "Travel_Rarely",
    "Department": "Sales",
    "DistanceFromHome": 10,
    "Education": 3,
    "EducationField": "Life Sciences",
    "EnvironmentSatisfaction": 2,
    "Gender": "Male",
    "JobInvolvement": 3,
    "JobLevel": 2,
    "JobRole": "Sales Executive",
    "JobSatisfaction": 2,
    "MaritalStatus": "Single",
    "MonthlyIncome": 4500,
    "NumCompaniesWorked": 2,
    "OverTime": "Yes",
    "PercentSalaryHike": 12,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 2,
    "StockOptionLevel": 0,
    "TotalWorkingYears": 8,
    "TrainingTimesLastYear": 2,
    "WorkLifeBalance": 2,
    "YearsAtCompany": 3,
    "YearsInCurrentRole": 2,
    "YearsSinceLastPromotion": 1,
    "YearsWithCurrManager": 2
}])

cat_cols = ohe.feature_names_in_
encoded = ohe.transform(new_employee[cat_cols])
encoded_df = pd.DataFrame(encoded,columns=ohe.get_feature_names_out(cat_cols), index=new_employee.index)

num_cols = ss.feature_names_in_
for col in num_cols:
    if col not in new_employee.columns:
        new_employee[col] = 0

X_new = pd.concat([new_employee[num_cols], encoded_df], axis=1)

prob = lr.predict_proba(X_new)[:, 1][0]

prediction = int(prob >= 0.35)
risk_score = int(prob * 100)
if risk_score >= 60:
    risk = "HIGH"
elif risk_score >= 30:
    risk = "MEDIUM"
else:
    risk = "LOW"

joblib.dump(X_new, "../Artifacts/X_New.pkl")

# BUSINESS INTERPRETATION LAYER
def risk_category(risk_score):
    if risk_score >=60:
        return "HIGH"
    elif risk_score >= 30:
        return "MEDIUM"
    else:
        return "LOW"

def hr_action_plan(risk_category):
    if risk_category == "HIGH":
        return [
            "Immediate manager discussion",
            "Compensation / salary review",
            "Reduce overtime workload",
            "Career growth or role change discussion"
        ]
    elif risk_category == "MEDIUM":
        return[
            "Engagement survey",
            "Training & upskilling opportunities",
            "Work-life balance review"
        ]
    else:
        return [
            "No immediate action required",
            "Continue regular monitoring"
        ]

def explain_risk(shap_df, top_n=5):
    explanations = []
    top_features = shap_df.head(top_n)

    for _, row in top_features.iterrows():
        feature = row["Feature"]
        impact = row["SHAP_Value"]

        if impact > 0:
            explanations.append(f"{feature} is increasing attrition risk")
        else:
            explanations.append(f"{feature} is reducing attrition risk")

    return explanations

print("\n--- EMPLOYEE ATTRITION RISK REPORT ---")
print(f"Attrition Probability : {prob:.2f}")
print(f"Risk Score            : {risk_score}")
print(f"Risk Category         : {risk}")

print("\nKey Risk Drivers:")
for reason in explain_risk(shap_df):
    print("•", reason)

print("\nRecommended HR Actions:")
for action in hr_action_plan(risk):
    print("✔", action)