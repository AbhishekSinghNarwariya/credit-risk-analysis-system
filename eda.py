import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("UCI_Credit_Card.csv")

print("✅ DATA LOADED SUCCESSFULLY")

print("\n🔹 First 5 rows:")
print(df.head())

print("\n🔹 Dataset Info:")
print(df.info())


# Check Missing Values
print("\n🔹 Missing Values:")
print(df.isnull().sum())


# Check Target Distribution
print("\n🔹 Target Distribution:")
print(df["default.payment.next.month"].value_counts())

# Basic Charts
sns.countplot(x="default.payment.next.month", data=df)
plt.title("Default vs Non-Default Customers")
plt.show()


# Age Distribution Analysis
plt.figure(figsize=(8,5))
sns.histplot(df["AGE"], bins=30)
plt.title("Age Distribution")
plt.show()


# Understand Payment Delays
sns.countplot(x="PAY_0", data=df)
plt.title("Payment Delay Status")
plt.show()


# Understanding Correlation
corr = df.corr()
plt.figure(figsize=(12,8))
sns.heatmap(corr)
plt.title("Correlation Heatmap")
plt.show()