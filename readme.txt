🔍 Employee Attrition Risk Scoring System

End-to-End Explainable AI with Business Decision Layer

📌 Project Overview

Employee attrition is a major challenge for organizations, leading to increased hiring costs, productivity loss, and team disruption.
This project delivers a production-style AI system that not only predicts employee attrition risk but also explains the reasons behind the prediction and recommends actionable HR interventions.

Unlike traditional ML projects focused only on accuracy, this system emphasizes:
	•	Explainability
	•	Business impact
	•	Decision intelligence
	•	Deployment readiness

⸻

🎯 Key Objectives
	•	Predict whether an employee is likely to leave the organization
	•	Quantify attrition risk using a Risk Score (0–100)
	•	Explain predictions using SHAP (Explainable AI)
	•	Convert model outputs into HR-friendly action plans
	•	Provide an interactive Streamlit dashboard for real-time usage

🧠 Solution Architecture

Employee Input
      ↓
Data Preprocessing
      ↓
ML Prediction
      ↓
Threshold-Based Risk Scoring
      ↓
SHAP Explainability
      ↓
Business Interpretation Layer
      ↓
HR Action Recommendations
      ↓
Streamlit Dashboard

🛠️ Tech Stack
	•	Programming Language: Python
	•	Data Handling: Pandas, NumPy
	•	Machine Learning: Scikit-learn
	•	Imbalanced Data: SMOTE (imbalanced-learn)
	•	Models Used:
	•	Logistic Regression (baseline & tuned)
	•	KNN
	•	Decision Tree
	•	Random Forest
	•	Gradient Boosting
	•	AdaBoost
	•	XGBoost
	•	Explainability: SHAP
	•	Deployment/UI: Streamlit
	•	Model Persistence: Joblib

🔬 Data Preprocessing & Feature Engineering
	•	Dropped non-informative columns (EmployeeNumber, Over18, etc.)
	•	Handled class imbalance using SMOTE
	•	One-Hot Encoded categorical variables
	•	Standardized numerical features using StandardScaler
	•	Prevented data leakage by:
	•	Fitting encoders/scalers only on training data
	•	Maintained feature consistency between training and inference

📊 Model Evaluation Strategy

Instead of relying only on accuracy, evaluation focused on business-critical metrics:
	•	Precision
	•	Recall (high priority to avoid missing potential leavers)
	•	F1-score
	•	Confusion Matrix

Threshold Tuning
	•	Adjusted default probability threshold (0.5 → 0.35)
	•	Improved recall for attrition class
	•	Reduced false negatives (missed resignations)

🧠 Explainable AI (SHAP)
	•	Implemented SHAP LinearExplainer with training data as background
	•	Generated local explanations per employee
	•	Identified top attrition drivers such as:
	•	Monthly Income
	•	Overtime
	•	Job Satisfaction
	•	Years at Company
	•	Ensured explainability during inference, not just training

🧩 Business Interpretation Layer (Key Differentiator)

Model outputs are converted into actionable HR insights:

Risk Levels
	•	Low Risk → No immediate action
	•	Medium Risk → Engagement & monitoring
	•	High Risk → Immediate HR intervention

Automated HR Action Plans
	•	Salary review
	•	Overtime reduction
	•	Career growth discussions
	•	Work-life balance improvements

This layer bridges the gap between ML predictions and real business decisions.

🖥️ Streamlit Dashboard Features
	•	Interactive employee data input
	•	Real-time attrition probability prediction
	•	Risk Score & Risk Category display
	•	SHAP-based explanation of predictions
	•	Clear HR action recommendations
	•	Ready for deployment (Streamlit Cloud / internal tools)

📁 Project Structure

Employee_Attrition_Prediction/
│
├── app.py                          # Streamlit application
├── Artifacts/
│   ├── LogisticRegression.pkl
│   ├── StandardScaler.pkl
│   ├── OneHotEncoder.pkl
│   ├── threshold.pkl
│   └── X_train.pkl                 # SHAP background data
│
├── Data/
│   ├── Raw/
│   └── Processed/
│
├── Explainability/
│   └── shap_utils.py
│
├── BusinessLogic/
│   └── decision_engine.py
│
├── requirements.txt
└── README.md

🚀 How to Run the Project

1️⃣ Clone the repository

git clone https://github.com/your-username/Employee-Attrition-Risk-Scoring-System.git
cd Employee-Attrition-Risk-Scoring-System

2️⃣ Create & activate virtual environment

python -m venv .venv
source .venv/bin/activate   # macOS/Linux
.venv\Scripts\activate      # Windows

3️⃣ Install dependencies

pip install -r requirements.txt

4️⃣ Run Streamlit app

streamlit run app.py

📌 Key Learnings
	•	Accuracy alone is not enough in real-world ML
	•	Explainability is essential for trust and adoption
	•	Business logic makes ML models actionable
	•	End-to-end thinking separates ML engineers from model builders

🎯 Future Enhancements
	•	Counterfactual explanations (“What should change to reduce risk?”)
	•	Model monitoring & drift detection
	•	Role-based dashboard views (HR vs Manager)
	•	Cloud deployment with authentication

👤 Author
Devansh
Aspiring AI/ML Engineer | End-to-End ML Systems | Explainable AI

📌 Actively seeking AI/ML opportunities
Let’s connect and collaborate!
