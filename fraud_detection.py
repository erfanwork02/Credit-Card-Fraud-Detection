import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression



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


print("\n Missing Value: ")
print(df.isnull().sum())

print("\n Total Missing Values: ")
print(df.isnull().sum().sum())


# Separate features and target

x = df.drop("Class", axis = 1)
y = df["Class"]

print("\n Features Shape: ")
print(x.shape)

print("\n Target Shape: ")
print(y.shape)


x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Features Shape:")
print(x_train.shape)

print("\nTesting Features Shape:")
print(x_test.shape)

# Train Logistic Regression model

model = LogisticRegression(max_iter= 1000)

model.fit(x_train, y_train)

print("\n Model Training Complete.")


# Make predictions

y_pred = model.predict(x_test)

print("\n Predictions Complete. ")
print("Number of Predictions: ", len(y_pred))
