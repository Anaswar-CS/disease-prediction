import pandas as pd
import numpy as np

df = pd.read_csv('diabetes.csv')

# These columns have 0s that are medically impossible
# (nobody has 0 blood pressure or 0 glucose)
# So we replace 0 with NaN (meaning "unknown")
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[zero_cols] = df[zero_cols].replace(0, np.nan)

print("Missing values BEFORE fixing:")
print(df.isnull().sum())

# Fill missing values with the median of each column
df[zero_cols] = df[zero_cols].fillna(df[zero_cols].median())

print("\nMissing values AFTER fixing:")
print(df.isnull().sum())

# Save the cleaned data
df.to_csv('diabetes_clean.csv', index=False)
print("\n✅ Cleaned data saved as diabetes_clean.csv!")