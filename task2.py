import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load the Dataset
df = pd.read_csv('/content/titanic_train.csv')

# Step 2: Display first few rows
print("First 5 rows:")
print(df.head())

# Step 3: Basic Info
print("\nDataset Info:")
print(df.info())

# Step 4: Summary Statistics
print("\nSummary Statistics:")
print(df.describe())

# Step 5: Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 6: Fill or drop missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop('Cabin', axis=1, inplace=True)  # Too many missing values

# Step 7: Data Visualization

# 1. Count of Survivors
sns.countplot(x='Survived', data=df)
plt.title('Survival Count (0 = No, 1 = Yes)')
plt.show()

# 2. Survival by Gender
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title('Survival by Gender')
plt.show()