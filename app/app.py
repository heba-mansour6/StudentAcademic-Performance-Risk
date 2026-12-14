"""AIE323 Data Mining - Student Academic Performance & Risk.

Streamlit deployment for the models saved by notebooks 03 and 04.
Run locally:   streamlit run app/app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
META_DIR = BASE_DIR / "metadata"
RESULTS_DIR = BASE_DIR.parent / "results"

SCENARIOS = {
    "A - with previous grades (G1, G2)": ("with_grades", "regression_with_grades"),
    "B - early warning (no grades)": ("early_warning", "regression_early_warning"),
}

# Columns the app builds itself, exactly as in the notebooks.
ENGINEERED = ["Previous_Grades_Avg", "Parental_Education_Avg", "Total_Alcohol"]

GROUPS = [
    ("Academic history", ["G1", "G2", "failures", "schoolsup", "paid", "higher"]),
    ("Student", ["school", "sex", "age", "address", "famsize", "traveltime",
                 "studytime", "absences", "health"]),
    ("Family", ["Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "guardian",
                "famrel", "famsup", "nursery"]),
    ("Lifestyle", ["activities", "internet", "romantic", "freetime", "goout",
                   "Dalc", "Walc", "reason"]),
]

DISCLAIMER = (
    "Risk estimates are **not definitive judgments** about a student. They are "
    "statistical estimates from a small survey dataset (395 students, two "
    "Portuguese schools) and must be read together with a teacher's own knowledge "
    "of the student."
)


@st.cache_resource
def load_models():
    """Load the five saved pipelines once per session."""
    return {
        "risk_with_grades": joblib.load(MODELS_DIR / "risk_classifier_with_grades.joblib"),
        "risk_early": joblib.load(MODELS_DIR / "risk_classifier_early_warning.joblib"),
        "reg_with_grades": joblib.load(MODELS_DIR / "grade_regressor_with_grades.joblib"),
        "reg_early": joblib.load(MODELS_DIR / "grade_regressor_early_warning.joblib"),
        "cluster": joblib.load(MODELS_DIR / "behaviour_cluster_pipeline.joblib"),
    }


@st.cache_data
def load_metadata():
    risk = json.loads((META_DIR / "risk_classifier_metadata.json").read_text())
    reg = json.loads((META_DIR / "regression_clustering_metadata.json").read_text())
    return risk, reg


@st.cache_data
def load_data():
    students = pd.read_csv(DATA_DIR / "student-mat.csv", sep=";")
    cluster_table = pd.read_csv(RESULTS_DIR / "cluster_summary_table.csv")
    reg_summary = pd.read_csv(RESULTS_DIR / "final_regression_summary.csv")
    return students, cluster_table, reg_summary


def input_columns_for(meta):
    """Columns the user must fill: everything except the engineered ones."""
    return [c for c in meta["input_columns"] if c not in ENGINEERED]


def grouped_columns(columns):
    """Split the input columns into labelled groups for the form."""
    placed, groups = set(), []
    for label, members in GROUPS:
        cols = [c for c in members if c in columns and c not in placed]
        if cols:
            groups.append((label, cols))
            placed.update(cols)
    leftover = [c for c in columns if c not in placed]
    if leftover:
        groups.append(("Other", leftover))
    return groups


def numeric_widget(col, meta):
    """Slider for numeric columns, bounded by the training range in the metadata."""
    low, high = meta["numeric_ranges"][col]
    low, high = float(low), float(high)
    key = f"in_{col}"
    whole = float(int(low)) == low and float(int(high)) == high
    if whole:
        return int(st.number_input(col, min_value=int(low), max_value=int(high),
                                   step=1, key=key))
    return float(st.number_input(col, min_value=low, max_value=high, step=0.5,
                                 key=key))


def categorical_widget(col, meta):
    values = meta["categorical_values"][col]
    return st.selectbox(col, options=values, key=f"in_{col}")


def default_value(col, meta):
    if col in meta["categorical_values"]:
        return meta["categorical_values"][col][0]
    low, high = meta["numeric_ranges"][col]
    return int(low) if float(int(low)) == float(low) else float(low)


def ensure_defaults(columns, meta):
    """Give every widget a starting value before it is created."""
    for col in columns:
        key = f"in_{col}"
        if key not in st.session_state:
            st.session_state[key] = default_value(col, meta)


def build_record(meta, values):
    """One-row DataFrame in the model's column order, with engineered features added."""
    record = dict(values)
    record["Previous_Grades_Avg"] = (record.get("G1", 0) + record.get("G2", 0)) / 2
    record["Parental_Education_Avg"] = (record["Medu"] + record["Fedu"]) / 2
    record["Total_Alcohol"] = record["Dalc"] + record["Walc"]
    row = pd.DataFrame([record])[meta["input_columns"]]
    return row


def validate(values, meta):
    """Check every value against the ranges and categories the models were trained on."""
    problems = []
    for col in input_columns_for(meta):
        value = values.get(col)
        if col in meta["categorical_values"]:
            if value not in meta["categorical_values"][col]:
                problems.append(f"{col}: '{value}' is not one of {meta['categorical_values'][col]}")
        else:
            low, high = meta["numeric_ranges"][col]
            if value is None or not (low <= float(value) <= high):
                problems.append(f"{col}: {value} is outside the training range {low}-{high}")
    if "G1" in values and "G2" in values:
        if not (0 <= float(values["G1"]) <= 20 and 0 <= float(values["G2"]) <= 20):
            problems.append("G1 and G2 must be between 0 and 20")
    return problems


def fill_example(columns, students):
    """Put a real student from the dataset into the widgets (useful for a demo)."""
    row = students.sample(1).iloc[0]
    for col in columns:
        value = row[col]
        key = f"in_{col}"
        if isinstance(value, str):
            st.session_state[key] = value
        elif float(int(value)) == float(value):
            st.session_state[key] = int(value)
        else:
            st.session_state[key] = float(value)


def predict_risk(model, row):
    """Return {class: probability} for one student."""
    proba = model.predict_proba(row)[0]
    return dict(zip([str(c) for c in model.classes_], [float(p) for p in proba]))


def predict_grade(model, row):
    """Predicted G3, clipped to the real 0-20 scale like the notebook does."""
    value = float(model.predict(row)[0])
    return min(max(value, 0.0), 20.0)


def predict_group(model, row, cluster_meta):
    """Behaviour group of the student, from the clustering pipeline."""
    group = int(model.predict(row[cluster_meta["input_columns"]])[0])
    return group


def risk_colour(label):
    return {"Low": "red", "Medium": "orange", "High": "green"}.get(label, "gray")


def show_risk(probabilities, model_name, metrics):
    top = max(probabilities, key=probabilities.get)
    st.markdown(f"**Predicted risk category: :{risk_colour(top)}[{top}]**")
    order = ["Low", "Medium", "High"]
    for label in order:
        if label in probabilities:
            st.progress(min(probabilities[label], 1.0),
                        text=f"{label}: {probabilities[label] * 100:.1f}%")
    st.caption(
        f"Model: {model_name}. Test accuracy {metrics['Accuracy']:.3f}, "
        f"macro F1 {metrics['Macro F1']:.3f}, recall for the Low (at-risk) class "
        f"{metrics['Low Recall']:.3f}. Missing an at-risk student is the costliest error, "
        "which is why Low recall matters more than plain accuracy."
    )


def show_grade(grade, metrics, scenario_is_early):
    st.markdown(f"**Predicted final grade (G3): {grade:.1f} / 20**")
    st.progress(min(grade / 20.0, 1.0))
    st.caption(
        f"Test MAE {metrics['MAE']:.2f} grade points, RMSE {metrics['RMSE']:.2f}, "
        f"R2 {metrics['R2']:.2f}."
    )
    if scenario_is_early:
        st.caption(
            "Early-warning regression: without previous grades the model is weak "
            "(R2 about 0.17), so treat this number as a rough indication only."
        )


def show_group(group, cluster_meta, cluster_table, students):
    name = cluster_meta["group_names"][str(group)]
    outcome = cluster_meta["group_outcomes"][str(group)]
    description = cluster_meta["group_descriptions"][str(group)]

    st.markdown(f"**Behaviour group: {name}**")
    st.caption(
        "Built with K-Means on behaviour, family and lifestyle features only. "
        "Grades were not used to form the groups, they are used here only to describe them."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Students in this group", f"{int(outcome['Students'])}",
              help="Share of the 395 students in the dataset")
    c2.metric("Mean final grade", f"{outcome['Mean_G3']:.1f} / 20")
    c3.metric("Share at risk (Low)", f"{outcome['Pct_Low']:.0f}%")

    st.write("**What makes this group different from the average student**")
    st.write("- Above average: " + ", ".join(description["higher_than_average"]))
    st.write("- Below average: " + ", ".join(description["lower_than_average"]))

    row = cluster_table[cluster_table["Group"] == group]
    if not row.empty:
        st.caption(
            f"This group ranks {int(row.iloc[0]['Risk Rank (1 = highest % Low)'])} of 5 "
            f"by share of at-risk students. Average absences {row.iloc[0]['Mean Absences']:.1f}, "
            f"average previous failures {row.iloc[0]['Mean Failures']:.2f}."
        )
    st.caption(
        "Clusters here are weakly separated (silhouette 0.09): they describe segments of a "
        "continuum, not natural categories."
    )


def group_charts(cluster_table, highlighted=None):
    table = cluster_table.copy()
    # Short "G0".."G4" labels keep the chart readable; the table below shows full names.
    table["Group"] = table["Name"].str.split(" ").str[0]
    table = table.set_index("Group")
    left, right = st.columns(2)
    with left:
        st.write("**Mean final grade by behaviour group**")
        st.bar_chart(table[["Mean G3"]], horizontal=True, sort=False)
    with right:
        st.write("**Share of at-risk (Low) students by behaviour group**")
        st.bar_chart(table[["% Low"]], horizontal=True, sort=False)
    if highlighted is not None:
        st.caption(f"The student above belongs to group {highlighted}.")
    st.dataframe(
        table[["Students", "Mean G3", "% Low", "% High", "Mean Failures", "Mean Absences"]]
    )


def model_charts(reg_summary, scenario_letter):
    subset = reg_summary[reg_summary["Scenario"] == scenario_letter].copy()
    subset["Model"] = subset["Model"].str.replace("Baseline: ", "")
    subset = subset.set_index("Model").sort_values("RMSE")
    left, right = st.columns(2)
    with left:
        st.write(f"**RMSE by model (scenario {scenario_letter})**")
        st.bar_chart(subset[["RMSE"]], horizontal=True, sort=False)
    with right:
        st.write(f"**MAE by model (scenario {scenario_letter})**")
        st.bar_chart(subset[["MAE"]], horizontal=True, sort=False)
    st.caption(
        "Lower is better. The mean baseline and the 'G3 = G2' baseline are the reference "
        "every model has to beat; a model that does not beat them is not worth deploying."
    )
    st.dataframe(subset[["MAE", "RMSE", "R2", "Within \u00b11", "Within \u00b12"]])


def render_form(columns, meta):
    """Build the input widgets in the sidebar and return the chosen values."""
    values = {}
    for label, cols in grouped_columns(columns):
        with st.sidebar.expander(label, expanded=(label == "Academic history")):
            for col in cols:
                if col in meta["categorical_values"]:
                    values[col] = categorical_widget(col, meta)
                else:
                    values[col] = numeric_widget(col, meta)
    return values


def data_tab(students):
    st.write(
        f"**{len(students)} students, {students.shape[1] - 1} attributes**, Mathematics "
        "course, UCI Student Performance dataset (Cortez & Silva, 2008). "
        "Source: https://archive.ics.uci.edu/dataset/320/student+performance"
    )
    st.write("**Distribution of the target (G3)**")
    counts = students["G3"].value_counts().sort_index().rename("Students")
    st.bar_chart(counts)
    zero = int((students["G3"] == 0).sum())
    st.caption(
        f"{zero} students ({zero / len(students) * 100:.1f}%) have G3 = 0. All of them have "
        "zero absences and a median G2 of 5, which points to students who did not sit the "
        "final exam rather than students who scored nothing all year. They are kept in the "
        "data because they are exactly the students a risk system should flag."
    )
    st.write("**Risk categories used by the classifier**")
    st.write("Low = 0-9 (below the pass mark), Medium = 10-14, High = 15-20.")


def main():
    st.set_page_config(page_title="Student Academic Performance & Risk",
                       page_icon="🎓", layout="wide")
    st.title("Student Academic Performance & Risk")
    st.caption("AIE323 Data Mining final project - UCI Student Performance dataset, "
               "395 secondary-school students.")
    st.info(DISCLAIMER)

    models = load_models()
    risk_meta, reg_meta = load_metadata()
    students, cluster_table, reg_summary = load_data()
    cluster_meta = reg_meta["clustering"]

    st.sidebar.header("Student details")
    scenario = st.sidebar.radio("Prediction scenario", list(SCENARIOS), index=0,
                                help="Scenario A uses the first two period grades; "
                                     "scenario B is the early-warning case with no grades.")
    risk_key, reg_key = SCENARIOS[scenario]
    rmeta, gmeta = risk_meta[risk_key], reg_meta[reg_key]
    columns = input_columns_for(rmeta)

    st.sidebar.button("Fill with a random student from the dataset",
                      on_click=fill_example, args=(columns, students),
                      help="Loads a real student so you can see the app work immediately.")
    ensure_defaults(columns, rmeta)
    values = render_form(columns, rmeta)

    problems = validate(values, rmeta)
    prediction = None
    if not problems:
        row = build_record(rmeta, values)
        risk_model = models["risk_with_grades"] if risk_key == "with_grades" else models["risk_early"]
        reg_model = models["reg_with_grades"] if reg_key == "regression_with_grades" else models["reg_early"]
        prediction = {
            "risk": predict_risk(risk_model, row),
            "grade": predict_grade(reg_model, row),
            "group": predict_group(models["cluster"], row, cluster_meta),
        }

    tab_predict, tab_groups, tab_models, tab_data = st.tabs(
        ["Prediction", "Behaviour groups", "Model performance", "About the data"])

    with tab_predict:
        if problems:
            st.error("Some inputs are outside the values the models were trained on:")
            for problem in problems:
                st.write("- " + problem)
        else:
            left, right = st.columns(2)
            with left:
                show_risk(prediction["risk"], rmeta["model_name"], rmeta["test_metrics"])
            with right:
                show_grade(prediction["grade"], gmeta["test_metrics"],
                           scenario.startswith("B"))
            st.divider()
            show_group(prediction["group"], cluster_meta, cluster_table, students)

    with tab_groups:
        st.write("Students were grouped with K-Means on 20 behaviour, family and lifestyle "
                 "features, with the grades deliberately left out. The grades are used "
                 "afterwards only to check whether the groups differ in performance.")
        group_charts(cluster_table,
                     prediction["group"] if prediction else None)

    with tab_models:
        st.write("Test-set results, taken from the notebooks. The best model in each "
                 "scenario is chosen by cross-validation on the training data, never by the "
                 "test score.")
        letter = "A" if scenario.startswith("A") else "B"
        model_charts(reg_summary, letter)
        st.write("**Risk classifier, test-set metrics**")
        metrics = pd.DataFrame([rmeta["test_metrics"]]).T.rename(columns={0: "value"})
        st.dataframe(metrics.style.format("{:.3f}"))

    with tab_data:
        data_tab(students)


main()
