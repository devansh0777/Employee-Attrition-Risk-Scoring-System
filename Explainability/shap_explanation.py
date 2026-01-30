import shap
import joblib
import pandas as pd
lr=joblib.load("/Users/devansh/Employee_Attrition_Prediction/Artifacts/LogisticRegression.pkl")
X_train=joblib.load("../Artifacts/X_train.pkl")
X_new=joblib.load("../Artifacts/X_New.pkl")
explainer = shap.LinearExplainer(
    lr,
    X_train,
    feature_perturbation="interventional"
)
shap_values = explainer.shap_values(X_new)

shap_df = pd.DataFrame({
    "Feature": X_new.columns,
    "SHAP_Value": shap_values[0]
})

# Sort by impact
shap_df["Abs_SHAP"] = shap_df["SHAP_Value"].abs()
shap_df = shap_df.sort_values("Abs_SHAP", ascending=False)

print(shap_df.head(10))
top_factors = shap_df.head(5)

print("\nTop Attrition Risk Drivers:")
for _, row in top_factors.iterrows():
    direction = "increases" if row["SHAP_Value"] > 0 else "decreases"
    print(f"• {row['Feature']} {direction} attrition risk")

joblib.dump(shap_df, "../Artifacts/shap_df.pkl")