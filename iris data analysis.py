# Iris Dataset Analysis Assignment

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Data Loading and Exploration ---

from sklearn.datasets import load_iris

try:
    iris = load_iris(as_frame=True)
    df = iris.frame
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))
    print("Dataset loaded successfully.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    df = pd.DataFrame()

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values per column:")
print(df.isnull().sum())

# Clean missing values if any
if df.isnull().any().any():
    df = df.dropna()
    print("\nMissing values found and dropped.")
else:
    print("\nNo missing values found.")

# --- 2. Basic Data Analysis ---

print("\nBasic statistics:")
print(df.describe())

# Mean of numerical columns grouped by species
grouped_means = df.groupby('species').mean(numeric_only=True)
print("\nMean of numerical columns by species:")
print(grouped_means)

# Observations
print("\nObservations:")
for col in iris.feature_names:
    max_species = grouped_means[col].idxmax()
    print(f"- {max_species.capitalize()} has the highest mean {col}.")

# --- 3. Data Visualization ---

sns.set(style="whitegrid")

# 1. Line chart: Cumulative Sepal Length for Setosa (simulates trend/time-series)
plt.figure(figsize=(8, 5))
setosa = df[df['species'] == 'setosa']
plt.plot(setosa.index, setosa['sepal length (cm)'].cumsum(), label='Cumulative Sepal Length (Setosa)')
plt.title('Cumulative Sepal Length Over Samples (Setosa)')
plt.xlabel('Sample Index')
plt.ylabel('Cumulative Sepal Length (cm)')
plt.legend()
plt.tight_layout()
plt.show()

# 2. Bar chart: Average petal length per species
plt.figure(figsize=(7, 5))
sns.barplot(x='species', y='petal length (cm)', data=df, ci=None, palette='pastel')
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.tight_layout()
plt.show()

# 3. Histogram: Sepal Width Distribution
plt.figure(figsize=(7, 5))
sns.histplot(df['sepal width (cm)'], bins=15, kde=True, color='teal')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# 4. Scatter plot: Sepal Length vs. Petal Length by species
plt.figure(figsize=(8, 6))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette='deep')
plt.title('Sepal Length vs. Petal Length by Species')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.tight_layout()
plt.show()

# --- Findings / Observations ---
# - No missing values in the Iris dataset.
# - Virginica species shows the highest mean in most features.
# - Sepal width is approximately normally distributed.
# - Clear species separation is visible in the scatter plot, indicating good feature separation for classification.