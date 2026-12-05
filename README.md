# StudentAcademic-Performance-Risk


## Dataset

- **Source:** [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)
- **File used:** `student-mat.csv` (Mathematics course, `;` separated)
- **Size:** 395 students, 33 attributes
- **Target:** `G3` (final grade, 0-20)
- **Attribute groups:** demographic (sex, age, address), family (Medu, Fedu, Mjob, Fjob, famrel),
  behavioral (studytime, goout, Dalc, Walc, absences), academic (failures, schoolsup, paid, higher),
  and period grades (`G1`, `G2`).
- **Prediction scenario:** predictions are made after the first and second period grades (G1, G2) are available.

## Progress So Far

### 1. Data Understanding & Quality Checks
- **Missing values:** none. **Duplicates:** none.
- **Outliers (IQR rule):** 212 flagged values, mostly in `failures` (83), `studytime` (27) and
  `famrel` (26). They are ordinal survey answers, so they were **kept**.
- **Zero final grades:** 38 students (9.6%) have `G3 = 0`. All 38 have `absences = 0` and
  `G1 > 0`, which suggests dropout or missed final exam rather than real zero performance.
  They were kept because they represent at-risk students.

### 2. Exploratory Data Analysis
10+ visualizations with written interpretations (boxplots, G3 distribution, gender, study time,
G1/G2/absences/failures vs G3, correlation heatmap).

Key findings:
- `G2` and `G3` are strongly correlated (r = 0.90); `G1` is also strongly related to `G3`.
- `failures` is negatively correlated with `G3` (r = -0.36).
- More study time is only slightly linked to higher grades, and the groups overlap heavily.

### 3. Grade Categories (Risk Levels)
| Category | Grade range | Students | Share |
|---|---|---|---|
| Low | 0-9 | 130 | 32.91% |
| Medium | 10-14 | 192 | 48.61% |
| High | 15-20 | 73 | 18.48% |

The threshold of 10 is the passing grade. `Grade_Category` is excluded from the input features
because it is derived from `G3` (data leakage).

### 4. Preprocessing (leakage-safe)
- 80/20 train-test split (316 / 79 students, `random_state=42`).
- `ColumnTransformer` + `Pipeline`: median/most-frequent imputation, `StandardScaler` for
  numerical features, `OneHotEncoder(handle_unknown='ignore')` for categorical features.
- All transformers are **fitted on the training set only**.

### 5. Feature Engineering
| New feature | Formula |
|---|---|
| `Previous_Grades_Avg` | (G1 + G2) / 2 |
| `Parental_Education_Avg` | (Medu + Fedu) / 2 |
| `Total_Alcohol` | Dalc + Walc |

### 6. Feature Selection and PCA
- **SelectKBest** (`f_regression`, k = 10) on the engineered feature set.
- **PCA** (95% variance): 61 encoded features reduced to **29 components** (95.43% variance, about 52.5% reduction).

### 7. Feature Set Comparison
Same Random Forest Regressor (100 trees) on each feature set, single train-test split:

| Feature Set | RMSE | R2 |
|---|---|---|
| Original (61 -> encoded) | about 2.01 | 0.803 |
| Engineered | **1.908** | **0.822** |
| Selected (10 features) | about 2.33 | 0.735 |
| PCA (29 components) | 2.503 | 0.695 |

**5-fold cross-validation** (Original vs Engineered):

| Feature Set | Mean RMSE | Std |
|---|---|---|
| Original | **1.619** | 0.335 |
| Engineered | 1.652 | 0.358 |

**Conclusion:** the Engineered set won on the single split, but cross-validation showed no consistent
improvement (Original was slightly better and more stable). Selection and PCA both reduced
accuracy. Both Original and Engineered features will be considered in the modeling stage.

**Note:** the high R2 values are largely driven by `G1` and `G2`, which are consistent with the
prediction scenario above but make the models depend heavily on previous grades.

## Status

| Stage | Status | Owner |
|---|---|---|
| Dataset + EDA + Preprocessing | Done | [Noor Refaat] |
| Grade categories + Feature engineering + Feature selection + PCA + comparison | Done | Heba Mohamed |
| Classification (LR, DT, RF) | To do | [Name] |
| Regression + K-Means | To do | [Name] |
| Streamlit app | To do | [Name] |
| Report + presentation | To do | [Name] |
