import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv('diabetes.csv')

print("=== DATASET OVERVIEW ===")
print("Rows and Columns:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn names:", df.columns.tolist())
print("\nMissing values:", df.isnull().sum().sum())
print("\nDiabetic vs Non-Diabetic:")
print(df['Outcome'].value_counts())

# Show a chart
sns.countplot(x='Outcome', data=df)
plt.title('0 = No Diabetes | 1 = Diabetes')
plt.savefig('chart.png')
plt.show()