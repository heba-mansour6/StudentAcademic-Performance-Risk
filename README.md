# StudentAcademic-Performance-Risk

**Live app:** <!-- TODO: paste the deployed Streamlit URL here, then delete this comment -->
_TODO: deployed app URL goes here (Streamlit Community Cloud). The app is served from `app/app.py`._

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

## Part C – Classification (Member 3)

**Notebook:** [`notebooks/03_Classification_Model.ipynb`](notebooks/03_Classification_Model.ipynb) (self-contained; upload `student-mat.csv` to Colab, then *Run all*)

**Goal:** predict each student's risk category (`Low` 0-9, `Medium` 10-14, `High` 15-20).

### 1. Preprocessing (leakage-safe)

- `G3` and `Grade_Category` are excluded from the inputs (the category is derived from `G3`).
- Stratified 80/20 split (316 / 79, `random_state=42`), so class proportions are preserved.
- Imputation, scaling and one-hot encoding are inside a `Pipeline`, fitted on training folds only.
- Two scenarios: **A** = with `G1`, `G2` (35 features, mid-year) and **B** = early warning, without any grades (32 features).

### 2. Models

| Model | Role |
|---|---|
| Dummy (Most Frequent, Stratified) | Baseline |
| Logistic Regression | Linear, interpretable |
| Decision Tree | Rule-based, explainable in the app |
| Random Forest | Non-linear ensemble |

Class imbalance is handled with `class_weight='balanced'` (no SMOTE on only 395 students), treated as a hyperparameter in the grid search.

### 3. Tuning and Evaluation

- `GridSearchCV`, Stratified 5-Fold on the training set only, scoring = **Macro F1**.
- Best model is chosen by **CV Macro F1**, never by the test score.
- Metrics: Accuracy, Balanced Accuracy, Macro F1, **Low Recall** (missing an at-risk student is the costliest error), ROC-AUC (OvR), confusion matrices.

### 4. Results (test set, 79 students)

**Scenario A – with G1, G2**

| Model | Accuracy | Macro F1 | Low Recall | ROC-AUC | CV Macro F1 |
|---|---|---|---|---|---|
| Baseline: Most Frequent | 0.481 | 0.217 | 0.000 | 0.500 | 0.218 |
| Baseline: Stratified Random | 0.405 | 0.371 | 0.346 | 0.524 | 0.348 |
| Logistic Regression (tuned) | 0.835 | 0.836 | 0.923 | 0.969 | 0.848 |
| **Decision Tree (tuned, selected)** | 0.873 | 0.894 | 0.885 | 0.954 | **0.910** |
| Random Forest (tuned) | 0.886 | 0.904 | 0.885 | 0.965 | 0.909 |

The tuned Decision Tree (`max_depth=3`, `min_samples_leaf=3`) was selected by the highest CV Macro F1. It is practically tied with Random Forest (0.910 vs 0.909), and it is far simpler and easier to explain in the app. Tuning also removed the overfitting of the default models (train accuracy 1.00 → 0.905).

**Scenario B – early warning (no grades)**

| Model | Accuracy | Macro F1 | Low Recall | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.519 | 0.480 | 0.462 | 0.597 |
| Decision Tree | 0.544 | 0.379 | 0.423 | 0.589 |
| **Random Forest (selected)** | 0.570 | 0.542 | 0.538 | 0.641 |

Removing `G1`/`G2` lowers Macro F1 by **0.35**.

### 5. Error Analysis (Scenario A, best model)

- 69 / 79 correct (87.3%); all 10 errors are **neighbour errors**, and **0** are Low↔High.
- Missed at-risk students: **3 of 26** `Low` students; false alarms: 7.
- `High` is predicted perfectly (precision and recall 1.00); `Low` has the lowest precision (0.77).
- Students with `G3 = 0` (9 in the test set) were classified correctly 88.9% of the time, because they fall in `Low`, so the category thresholds hide the large error that regression has on them.

### 6. Key Findings

1. Every real model beats the baselines; the "Most Frequent" baseline never detects an at-risk student (Low recall 0).
2. `G2` is by far the most important feature in Scenario A (permutation importance 0.59, all other features about 0).
3. All mistakes are between neighbouring categories, caused by the hard thresholds at 10 and 15.
4. Without grades (Scenario B) performance drops sharply (Macro F1 0.89 → 0.54); the strongest non-academic factors are `failures`, `absences` and `Medu`.
5. The early-warning model is only a screening tool; its output must be shown as an estimate, not a decision.

### 7. Saved Files

`risk_classifier_with_grades.joblib`, `risk_classifier_early_warning.joblib`, `risk_classifier_metadata.json`

Both models are full Pipelines that accept a raw `DataFrame`, so inference preprocessing matches training (verified: the reloaded model reproduces the original predictions).

## Part D – Regression and Clustering (Member 4)

**Notebook:** [`notebooks/04_Regression_Clustering.ipynb`](notebooks/04_Regression_Clustering.ipynb) (self-contained; upload `student-mat.csv` to Colab, then *Run all*)

### 1. Regression: predicting G3

- Same stratified split as Member 3, same Scenarios A (with `G1`, `G2`) and B (without).
- Leakage-safe `Pipeline`; predictions clipped to 0-20.
- Baselines: **Mean** (RMSE 4.99) and **G3 = G2** (RMSE 2.56, R² 0.74).
- Models: Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting. `GridSearchCV` (5-fold, RMSE) on the training set only; best model chosen by **CV RMSE**.

| Scenario | Best model | MAE | RMSE | R² |
|---|---|---|---|---|
| A – with G1, G2 | Gradient Boosting | 1.25 | 2.06 | 0.83 |
| B – early warning | Gradient Boosting | 3.44 | 4.55 | 0.17 |

- `G2` is by far the top feature (permutation importance), then `absences`.
- Students with `G3 = 0` cause most of the error: RMSE 2.06 for all students vs 1.23 without them.
- Converted to risk categories, the regressor gets Accuracy 0.85 and Low Recall 0.92.

### 2. Clustering: student behaviour groups

- 20 behaviour / lifestyle / family features; **grades excluded** so they can validate the groups afterwards.
- `absences` log-transformed, all features scaled.
- K chosen with elbow, Silhouette, Calinski-Harabasz and Davies-Bouldin → **K = 5**.
- Silhouette is low (0.09), so the groups are segments of a continuum. K-Means vs Ward agreement ARI = 0.36; stability ARI = 0.76 (random starts) / 0.69 (subsamples).

| Group | Students | Mean G3 | % Low | Profile |
|---|---|---|---|---|
| 0 | 116 | 9.4 | 37% | Less educated parents, little family support |
| 1 | 47 | 9.5 | 45% | Receive school support, younger |
| 2 | 153 | 12.0 | 20% | Educated parents, family support, few failures |
| 3 | 20 | 6.8 | 65% | Most failures, no wish for higher education |
| 4 | 59 | 10.3 | 37% | High alcohol, going out, most absences |

Groups differ significantly in G3 (ANOVA p < 0.001) although grades were not used to build them, but they explain only 9.5% of its variance (eta² = 0.095). They are descriptive segments, **not labels for individual students**.

### 3. Key Findings

1. `G2` dominates grade prediction; ML beats the "G3 = G2" baseline only modestly.
2. Without previous grades the prediction is weak (R² 0.17).
3. `G3 = 0` students are the main error source and need a two-stage model (future work).
4. Group 3 is the highest-risk segment (65% Low); Group 2 the lowest (20%).
5. Behaviour clusters are weakly separated but still carry information about academic risk.

### 4. Saved Files

`grade_regressor_with_grades.joblib`, `grade_regressor_early_warning.joblib`, `behaviour_cluster_pipeline.joblib` (assigns a new student to a group), `regression_clustering_metadata.json`, `cluster_summary_table.csv`

## How to run

### The web app

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

The app opens at `http://localhost:8501`. It loads the saved pipelines from `app/models/`, the
metadata from `app/metadata/` and the charts from `results/`, so keep the repository structure as
it is. Two scenarios are available in the sidebar: **A** uses the first two period grades,
**B** is the early-warning case with no grades.

Deployment: push the repository, then create the app on
[Streamlit Community Cloud](https://share.streamlit.io) with `app/app.py` as the main file path.
`requirements.txt` is installed automatically. **Keep `scikit-learn==1.6.1`**: the saved
`.joblib` pipelines were pickled with that version and do not load on newer releases.

### The notebooks

The four notebooks run in order and each one is self-contained:

| Notebook | Contents |
|---|---|
| [`notebooks/01_EDA_Preprocessing.ipynb`](notebooks/01_EDA_Preprocessing.ipynb) | Dataset understanding, quality checks, EDA visualisations |
| [`notebooks/02_Feature_Engineering_Selection_PCA.ipynb`](notebooks/02_Feature_Engineering_Selection_PCA.ipynb) | Grade categories, engineered features, SelectKBest, PCA, feature-set comparison |
| [`notebooks/03_Classification_Model.ipynb`](notebooks/03_Classification_Model.ipynb) | Baselines, Logistic Regression, Decision Tree, Random Forest, tuning, error analysis |
| [`notebooks/04_Regression_Clustering.ipynb`](notebooks/04_Regression_Clustering.ipynb) | Regression models, K-Means and Ward clustering, validation of the groups |

To run one in Colab: open the notebook, upload `student-mat.csv` from `app/data/` to the session
(Files panel), then *Runtime > Run all*. Notebooks 03 and 04 also re-save the models and metadata
used by the app.

## Status

| Stage | Status | Owner |
|---|---|---|
| Dataset + EDA + Preprocessing | Done | Noor Refaat |
| Grade categories + Feature engineering + Feature selection + PCA + comparison | Done | Heba Mohamed |
| Classification (LR, DT, RF, tuning, error analysis) | Done | Salma Waleed |
| Regression + K-Means clustering | Done | Rahma Ahmed |
| Streamlit app (`app/app.py`) | Built, deployment pending | Youmna |
| PDF report + presentation + recorded demo | In progress | Malak |
