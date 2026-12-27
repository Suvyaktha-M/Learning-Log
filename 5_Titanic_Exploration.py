# Import Libraries
import pandas as pd
import seaborn as sns

# ===========================
# Load Titanic Dataset
# ===========================
df = sns.load_dataset("titanic")

# ===========================
# Display Data
# ===========================
print("First 5 Rows:")
print(df.head())

print("\nLast 5 Rows:")
print(df.tail())

print("\nRandom 5 Rows:")
print(df.sample(5))

# ===========================
# Dataset Information
# ===========================
print("\nShape of Dataset:")
print(df.shape)

print("\nNumber of Rows:")
print(df.shape[0])

print("\nNumber of Columns:")
print(df.shape[1])

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

# ===========================
# Statistical Summary
# ===========================
print("\nStatistical Summary:")
print(df.describe())

print("\nSummary Including Categorical Columns:")
print(df.describe(include='all'))

# ===========================
# Missing Values
# ===========================
print("\nMissing Values:")
print(df.isnull().sum())

# ===========================
# Duplicate Values
# ===========================
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# ===========================
# Unique Values
# ===========================
print("\nUnique Values in Each Column:")
print(df.nunique())

print("\nUnique Passenger Classes:")
print(df["class"].unique())
