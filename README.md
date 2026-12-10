# Task 1: Data Cleaning & Preprocessing (Titanic Dataset)

Cleaning and preparing the raw Titanic dataset so it is ready for machine learning.

**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## Files

| File | Description |
|---|---|
| `task1_data_cleaning.py` | Full preprocessing script |
| `Titanic-Dataset.csv` | Raw input dataset (891 rows, 12 columns) |
| `Titanic-Cleaned.csv` | Cleaned output dataset (721 rows, 9 columns) |
| `boxplot_before.png` | Boxplots of `Age` and `Fare` before outlier removal |
| `boxplot_after.png` | Boxplots of `Age` and `Fare` after outlier removal |

## What was done

1. **Explored the data:** checked shape, data types, summary statistics and null counts. `Age` (~20%), `Cabin` (~77%) and `Embarked` (2 rows) had missing values.
2. **Handled missing values:**
   - `Age` filled with the median
   - `Embarked` filled with the mode
   - `Cabin` dropped (too sparse)
   - `PassengerId`, `Name` and `Ticket` dropped (identifiers with no predictive value)
3. **Encoded categorical features:**
   - `Sex` mapped to 0/1
   - `Embarked` one-hot encoded (`Embarked_Q`, `Embarked_S`)
4. **Standardized numerical features:** `Age`, `Fare`, `SibSp` and `Parch` scaled with `StandardScaler` (mean 0, std 1).
5. **Removed outliers:** visualized `Age` and `Fare` with boxplots and removed rows outside 1.5 x IQR, which dropped 170 rows (891 to 721).

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python task1_data_cleaning.py
```

The script reads `Titanic-Dataset.csv` from the same folder and writes `Titanic-Cleaned.csv` and the two boxplot images.

## Notes

- Median imputation of `Age` creates a spike at one value, which narrows the IQR and flags more `Age` outliers than the raw distribution would.
- Removing `Fare` outliers mostly removes first-class passengers, so this step changes the make-up of the data. For modelling, capping extreme values instead of removing them may be preferable.
