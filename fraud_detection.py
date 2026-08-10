import pandas as pd

df= pd.read_csv("Data/creditcard.csv")

print("#" * 50)
print("\n Credit Card Fraud detection Dataset")
print("#" * 50)


print("\nDataset Shape:")
print(df.shape)

print("\n Column Names: ")
print(df.columns)

print("\n Dataset Information: ")
print(df.info())

print("\n Summaty Statistics: ")
print(df.describe())


# Class Distribution  

print("\n Class Distribution: ")
print(df["Class"].value_counts())

print("\n Class Distribution Percentage: ")
print(df["Class"].value_counts(normalize = True) * 100)
