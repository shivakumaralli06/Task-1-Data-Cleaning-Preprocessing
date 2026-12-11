import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

df=pd.read_csv("Titanic-Dataset.csv")

print("Dataset Loaded Successfully!")
print(df.head())

# 2. Explore Dataset
print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# 3. Handle Missing Values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Remove Cabin due to many missing values
df.drop(columns=["Cabin"], inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# 4. Remove Unnecessary Columns
df.drop(columns=["PassengerId", "Name", "Ticket"], inplace=True)

# 5. Encode Categorical Variables
df = pd.get_dummies(
    df,
    columns=["Sex", "Embarked"],
    drop_first=True,
    dtype=int
)

print("\nCategorical Encoding Completed!")
print(df.head())

# 6. Detect Outliers Using Boxplot
plt.figure(figsize=(10, 5))
sns.boxplot(data=df[["Age", "Fare"]])
plt.title("Boxplot Before Outlier Removal")
plt.savefig("boxplot_before.png")
plt.show()

# 7. Remove Fare Outliers Using IQR
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df = df[
    (df["Fare"] >= lower_bound) &
    (df["Fare"] <= upper_bound)
].copy()

print("\nOutliers Removed Successfully!")

# 8. Standardize Numerical Features
scaler = StandardScaler()

df[["Age", "Fare"]] = scaler.fit_transform(
    df[["Age", "Fare"]]
)

print("\nFeature Scaling Completed!")

# 9. Visualize After Preprocessing
plt.figure(figsize=(10, 5))
sns.boxplot(data=df[["Age", "Fare"]])
plt.title("Boxplot After Preprocessing")
plt.savefig("boxplot_after.png")
plt.show()

# 10. Save Cleaned Dataset
df.to_csv("cleaned_titanic.csv", index=False)

print("\n================================")
print("DATA PREPROCESSING COMPLETED!")
print("Cleaned dataset saved successfully.")
print("================================")
