"""
Task 1: Data Cleaning & Preprocessing  (Titanic dataset)
Tools: Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------
# 1. Import the dataset and explore basic info
# ---------------------------------------------------------------
df = pd.read_csv("Titanic-Dataset.csv")

print("Shape:", df.shape)
print("\n--- First rows ---")
print(df.head())
print("\n--- Info (dtypes / non-null counts) ---")
df.info()
print("\n--- Missing values ---")
nulls = df.isnull().sum()
print(pd.DataFrame({"missing": nulls, "percent": (nulls / len(df) * 100).round(1)}))
print("\n--- Summary statistics ---")
print(df.describe())

# ---------------------------------------------------------------
# 2. Handle missing values
# ---------------------------------------------------------------
# Age (~20% missing, numeric)      -> median (robust to skew/outliers)
# Embarked (2 missing, categorical)-> mode (most frequent port)
# Cabin (~77% missing)             -> too sparse to impute, drop
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df = df.drop(columns=["Cabin"])

# Identifier-like columns carry no predictive signal for a model
df = df.drop(columns=["PassengerId", "Name", "Ticket"])

print("\nMissing values after imputation:", df.isnull().sum().sum())

# ---------------------------------------------------------------
# 3. Convert categorical features to numerical (encoding)
# ---------------------------------------------------------------
# Sex: binary -> label encoding;  Embarked: nominal -> one-hot (drop first to avoid redundancy)
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True, dtype=int)

print("\nColumns after encoding:", list(df.columns))

# ---------------------------------------------------------------
# 4. Normalize / standardize numerical features
# ---------------------------------------------------------------
# Only continuous/count features are scaled; binary flags and the target are left as-is.
num_cols = ["Age", "Fare", "SibSp", "Parch"]
scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

print("\nMean/Std of scaled columns:")
print(df[num_cols].agg(["mean", "std"]).round(3))

# ---------------------------------------------------------------
# 5. Visualize outliers with boxplots, then remove them (IQR rule)
# ---------------------------------------------------------------
out_cols = ["Age", "Fare"]  # SibSp/Parch are small counts; high values are real, so kept

def boxplots(data, title, path):
    fig, axes = plt.subplots(1, len(out_cols), figsize=(10, 4))
    for ax, col in zip(axes, out_cols):
        sns.boxplot(y=data[col], ax=ax, color="skyblue")
        ax.set_title(col)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

boxplots(df, "Before outlier removal (standardized)", "boxplot_before.png")

# IQR rule is unaffected by standardization (a linear rescale), so the same rows are flagged.
mask = pd.Series(True, index=df.index)
for col in out_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = ((df[col] < low) | (df[col] > high)).sum()
    print(f"{col}: bounds = ({low:.2f}, {high:.2f}), outliers = {n_out}")
    mask &= df[col].between(low, high)

df_clean = df[mask].reset_index(drop=True)
print(f"\nRows before: {len(df)}, after outlier removal: {len(df_clean)} "
      f"({len(df) - len(df_clean)} removed)")

boxplots(df_clean, "After outlier removal (standardized)", "boxplot_after.png")

# ---------------------------------------------------------------
# Save the cleaned dataset
# ---------------------------------------------------------------
df_clean.to_csv("Titanic-Cleaned.csv", index=False)
print("\nSaved Titanic-Cleaned.csv", df_clean.shape)
print(df_clean.head())
