import pandas as pd

df=pd.read_csv("/Users/devansh/Employee_Attrition_Prediction/Data/Raw/HR-Employee-Attrition.csv")
pd.set_option('display.max_columns', None)
print(df.head())

print(df.info())

print(df.shape)

print(df.isnull().sum())

print(df.duplicated().sum())

print(df.describe())

print(df.columns)

print(df["Attrition"].value_counts())