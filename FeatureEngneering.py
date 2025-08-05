import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, PolynomialFeatures

# --- Sample DataFrame ---
data = {
    "Name": ["Ali", "Sara", "John", "Ali", "Sara"],
    "Age": [25, 30, 22, 25, 28],
    "City": ["Lahore", "Islamabad", "Karachi", "Lahore", "Karachi"],
    "JoinDate": pd.to_datetime(["2020-01-01", "2019-05-10", "2021-03-15", "2020-01-01", "2022-07-01"]),
    "Salary": [50000, 60000, 45000, 52000, 58000]
}
df = pd.DataFrame(data)
print("Original DataFrame:\n", df)

# --- 1. Creating New Features ---
df["Salary_K"] = df["Salary"] / 1000  # in thousands
df["Is_Young"] = df["Age"] < 26
print("\nNew Features:\n", df[["Salary_K", "Is_Young"]])

# --- 2. Label Encoding (convert categories to numbers) ---
le = LabelEncoder()
df["City_Code"] = le.fit_transform(df["City"])
print("\nLabel Encoded Cities:\n", df[["City", "City_Code"]])

# --- 3. One-Hot Encoding ---
df_ohe = pd.get_dummies(df, columns=["City"], prefix="City")
print("\nOne-Hot Encoded:\n", df_ohe.head())

# --- 4. Binning Continuous Variables ---
df["AgeGroup"] = pd.cut(df["Age"], bins=[0, 25, 30, 100],
                        labels=["<25", "25-30", "30+"])
print("\nAge Groups:\n", df[["Age", "AgeGroup"]])

# --- 5. Date/Time Feature Extraction ---
df["JoinYear"] = df["JoinDate"].dt.year
df["JoinMonth"] = df["JoinDate"].dt.month
df["YearsInCompany"] = 2025 - df["JoinYear"]
print("\nDate-Based Features:\n", df[["JoinDate", "JoinYear", "JoinMonth", "YearsInCompany"]])

# --- 6. Scaling & Normalization ---

# MinMax Scaling
scaler = MinMaxScaler()
df["Salary_Normalized"] = scaler.fit_transform(df[["Salary"]])

# Standardization
std_scaler = StandardScaler()
df["Age_Standardized"] = std_scaler.fit_transform(df[["Age"]])

print("\nScaled Features:\n", df[["Salary_Normalized", "Age_Standardized"]])

# --- 7. Polynomial Features ---
poly = PolynomialFeatures(degree=2, include_bias=False)
age_salary = df[["Age", "Salary"]]
poly_features = poly.fit_transform(age_salary)
poly_df = pd.DataFrame(poly_features, columns=poly.get_feature_names_out(["Age", "Salary"]))
print("\nPolynomial Features:\n", poly_df.head())

# --- Final Engineered DataFrame (Subset for brevity) ---
print("\nFinal DataFrame (sample features):\n", df[["Name", "Age", "City", "City_Code", "Is_Young", "Salary_K", "AgeGroup", "JoinYear"]])
