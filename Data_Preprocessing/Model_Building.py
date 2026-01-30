import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
df=pd.read_csv("/Users/devansh/Employee_Attrition_Prediction/Data/Raw/HR-Employee-Attrition.csv")
print(df.head())

# DROP UNNECESSARY COLUMNS
df.drop(columns=["EmployeeNumber",
    "EmployeeCount",
    "Over18",
    "StandardHours",
    "MonthlyRate"],inplace=True)
print(df.shape)
print(df.info())

# SELECTING CATEGORY COLUMNS
cat_cols=df.select_dtypes(include="object").columns
cat_cols=cat_cols.drop("Attrition",errors="ignore")
print(cat_cols)
print(len(cat_cols))

# SELECTING NUMERIC COLUMNS
nums_cols=df.select_dtypes(include=["int64","float64"]).columns
print(nums_cols)

# LABEL ENCODING FOR TARGET VALUE
from sklearn. preprocessing import LabelEncoder
le = LabelEncoder()
le.fit(df["Attrition"])
df["Attrition"] = le.transform(df["Attrition"])

# ONE HOT ENCODING FOR CATEGORICAL COLUMNS
from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(drop="first", sparse_output=False)
encoded_array = ohe.fit_transform(df[cat_cols])
encoded_cols = ohe.get_feature_names_out(cat_cols)
print(len(encoded_cols))
df_encoded = pd.DataFrame(encoded_array,columns=encoded_cols,index=df.index)
num_cols = df.drop(columns=cat_cols).columns
df= pd.concat([df[num_cols], df_encoded], axis=1)
pd.set_option('display.max_columns', None)
print(df.info())

# STANDARDIZATION
from sklearn.preprocessing import StandardScaler
ss = StandardScaler()
ss.fit(df[nums_cols])
df[nums_cols]= ss.transform(df[nums_cols])
print(df.head())
print(df["Attrition"].value_counts())

# TRAIN TEST SPLIT DATA
from sklearn.model_selection import train_test_split
X=df.drop("Attrition",axis=1)
y=df["Attrition"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,stratify=y)

# BALANCING THE DATA USING SMOTE
from imblearn.over_sampling import SMOTE
smote=SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print("Before SMOTE:")
print(y_train.value_counts())
print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

# CHECKING CORRELATION
# plt.figure(figsize=(12,8))
# sns.heatmap(df.corr(), cmap="coolwarm", cbar=True)
# plt.show()

# NOW APPLY DIFFERENT CLASSIFICATION ALGORITHMS TO TRAIN THE MODEL
# AND EVALUATE THE RESULTS ACCURACY, PRECISON, F1 SCORE, RECALL

from sklearn.metrics import accuracy_score,precision_score,f1_score,recall_score,confusion_matrix
cm=confusion_matrix
acc=accuracy_score
pre=precision_score
rec=recall_score
f1=f1_score

# LOGISTIC REGRESSION
print("---------------------------------LOGISTIC REGRESSION------------------------------------------------")
from sklearn.linear_model import LogisticRegression
lr=LogisticRegression()
lr.fit(X_train_smote, y_train_smote)
y_prob = lr.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.35).astype(int)

print(cm(y_test,y_pred))
print(f"ACCURACY SCORE  : {accuracy_score(y_test,y_pred)*100}")
print(f"PRECISION SCORE : {precision_score(y_test,y_pred)*100}")
print(f"RECALL SCORE    : {recall_score(y_test,y_pred)*100}")
print(f"F1 SCORE        : {f1_score(y_test,y_pred)*100}")

print("------------------------------------------------NO SMOTE-----------------------------------------------------")
lr_no_smote = LogisticRegression(class_weight="balanced", max_iter=1000)
lr_no_smote.fit(X_train, y_train)
y_pred_ns = lr_no_smote.predict(X_test)
print(cm(y_test, y_pred_ns))
print(f"ACCURACY SCORE  : {accuracy_score(y_test,y_pred_ns)*100}")
print(f"PRECISION SCORE : {precision_score(y_test,y_pred_ns)*100}")
print(f"RECALL SCORE    : {recall_score(y_test,y_pred_ns)*100}")
print(f"F1 SCORE        : {f1_score(y_test,y_pred_ns)*100}")

print("----------------------------------------TUNE THE THRESHOLD TO 0.35--------------------------------------------")
y_prob = lr.predict_proba(X_test)[:, 1]
y_pred_custom = (y_prob >= 0.35).astype(int)
print(cm(y_test,y_pred_custom))
print(f"ACCURACY SCORE  : {accuracy_score(y_test,y_pred_custom)*100}")
print(f"PRECISION SCORE : {precision_score(y_test,y_pred_custom)*100}")
print(f"RECALL SCORE    : {recall_score(y_test,y_pred_custom)*100}")
print(f"F1 SCORE        : {f1_score(y_test,y_pred_custom)*100}")

# KNN
print("---------------------------------KNN------------------------------------------------")
from sklearn.neighbors import KNeighborsClassifier
knn=KNeighborsClassifier(n_neighbors=2)
knn.fit(X_train_smote, y_train_smote)
y_pred_knn=knn.predict(X_test)

print(cm(y_test,y_pred))
print(f"ACCURACY SCORE  : {accuracy_score(y_test,y_pred_knn)*100}")
print(f"PRECISION SCORE : {precision_score(y_test,y_pred_knn)*100}")
print(f"RECALL SCORE    : {recall_score(y_test,y_pred_knn)*100}")
print(f"F1 SCORE        : {f1_score(y_test,y_pred_knn)*100}")

# DECISION TREE
print("-----------------------------DECISION TREE---------------------------------------------")
from sklearn.tree import DecisionTreeClassifier
dtc=DecisionTreeClassifier(max_depth=None, random_state=42)
dtc.fit(X_train_smote, y_train_smote)
y_pred_dtc=dtc.predict(X_test)
print(cm(y_test,y_pred_dtc))
print(f"ACCURACY SCORE  : {accuracy_score(y_test,y_pred_dtc)*100}")
print(f"PRECISION SCORE : {precision_score(y_test,y_pred_dtc)*100}")
print(f"RECALL SCORE    : {recall_score(y_test,y_pred_dtc)*100}")
print(f"F1 SCORE        : {f1_score(y_test,y_pred_dtc)*100}")

#RANDOM FOREST
print("------------------------RANDOM FOREST--------------------------------------------------")
from sklearn.ensemble import RandomForestClassifier
rfc=RandomForestClassifier(n_estimators=200,max_depth=8,random_state=42,min_samples_leaf=10,class_weight="balanced")
rfc.fit(X_train, y_train)
y_pred_rfc=rfc.predict(X_test)
print(cm(y_test,y_pred_rfc))
print(f"ACCURACY SCORE  : {accuracy_score(y_test,y_pred_rfc)*100}")
print(f"PRECISION SCORE : {precision_score(y_test,y_pred_rfc)*100}")
print(f"RECALL SCORE    : {recall_score(y_test,y_pred_rfc)*100}")
print(f"F1 SCORE        : {f1_score(y_test,y_pred_rfc)*100}")

#BOOSTING
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
from xgboost import XGBClassifier

print("-------------------------GRADIENT_BOOSTING_CLASSIFIER------------------------------------")
gbc = GradientBoostingClassifier(n_estimators=500,learning_rate=0.05,max_depth=3,random_state=42)
gbc.fit(X_train, y_train)
y_pred_gbc=gbc.predict(X_test)
print(cm(y_test,y_pred_gbc))
print(f"ACCURACY SCORE  : {accuracy_score(y_test,y_pred_gbc)*100}")
print(f"PRECISION SCORE : {precision_score(y_test,y_pred_gbc)*100}")
print(f"RECALL SCORE    : {recall_score(y_test,y_pred_gbc)*100}")
print(f"F1 SCORE        : {f1_score(y_test,y_pred_gbc)*100}")


print("-------------------------THRESHOLD VALUE GRADIENT_BOOSTING_CLASSIFIER------------------------------------")
y_prob = gbc.predict_proba(X_test)[:, 1]
threshold = 0.30
y_pred_custom = (y_prob >= threshold).astype(int)
print(confusion_matrix(y_test, y_pred_custom))
print(f"ACCURACY SCORE  : {accuracy_score(y_test,y_pred_custom)*100}")
print(f"PRECISION SCORE : {precision_score(y_test,y_pred_custom)*100}")
print(f"RECALL SCORE    : {recall_score(y_test,y_pred_custom)*100}")
print(f"F1 SCORE        : {f1_score(y_test,y_pred_custom)*100}")

print("-------------------------XGB CLASSIFIER------------------------------------")
xgb=XGBClassifier(n_estimators=500,learning_rate=0.05,max_depth=4,eval_metric="logloss",random_state=42)
xgb.fit(X_train_smote, y_train_smote)
y_pred_xgb = xgb.predict(X_test)
print(cm(y_test,y_pred_xgb))
print(f"ACCURACY SCORE  : {accuracy_score(y_test,y_pred_xgb)*100}")
print(f"PRECISION SCORE : {precision_score(y_test,y_pred_xgb)*100}")
print(f"RECALL SCORE    : {recall_score(y_test,y_pred_xgb)*100}")
print(f"F1 SCORE        : {f1_score(y_test,y_pred_xgb)*100}")

print("------------------------ADABOOST CLASSIFIER--------------------------")
ada=AdaBoostClassifier(n_estimators=500,random_state=42)
ada.fit(X_train_smote, y_train_smote)
y_pred_ada=ada.predict(X_test)
print(cm(y_test,y_pred_ada))
print(f"ACCURACY SCORE  : {accuracy_score(y_test,y_pred_ada)*100}")
print(f"PRECISION SCORE : {precision_score(y_test,y_pred_ada)*100}")
print(f"RECALL SCORE    : {recall_score(y_test,y_pred_ada)*100}")
print(f"F1 SCORE        : {f1_score(y_test,y_pred_ada)*100}")

# SAVE THE BEST MODEL
import joblib
joblib.dump(ss, "../Artifacts/StandardScaler.pkl")
joblib.dump(ohe, "../Artifacts/OneHotEncoder.pkl")
BEST_THRESHOLD = 0.35
joblib.dump(BEST_THRESHOLD, "../Artifacts/threshold.pkl")
joblib.dump(lr, "../Artifacts/LogisticRegression.pkl")
joblib.dump(X_train, "../Artifacts/X_train.pkl")
joblib.dump(threshold, "../Artifacts/threshold.pkl")