import pandas as pd

df = pd.read_csv("data/raw/creditcard.csv")
print(df.shape)
print(df["Class"].value_counts())
print(df.isna().sum().sum(), "missing values")
print(df.duplicated().sum(), "duplicate rows")