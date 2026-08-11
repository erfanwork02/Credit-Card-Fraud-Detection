# Credit Card Fraud Detection

This project uses machine learning to detect fraudulent credit card transactions.

## Dataset

The dataset contains 284,807 credit card transactions.

- Normal transactions: 284,315
- Fraud transactions: 492
- Total features: 30
- Missing values: 0

The dataset is highly imbalanced, with fraud transactions representing only about 0.17% of all transactions.

Dataset source: Kaggle Credit Card Fraud Detection dataset.

## Model

I used Logistic Regression to classify transactions as normal or fraudulent.

The data was divided into:
- 80% training data
- 20% testing data

I also scaled the Time and Amount features and used class balancing because fraudulent transactions are very rare compared with normal transactions.

## Results

The model achieved:

- Accuracy: 97.55%
- Fraud cases in test data: 98
- Fraud correctly detected: 90
- Fraud missed: 8
- Fraud recall: 92%

## Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Dataset Download

The dataset is not included in this repository because the CSV file exceeds GitHub's file size limit.

Download the dataset from Kaggle and place `creditcard.csv` inside the `Data` folder.