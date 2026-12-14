"""AIE323 Data Mining - Bonus app: What-If Analysis + Smart Data Mining Assistant.

A second, separate Streamlit app for the AIE323 bonus tasks. It does not import
anything from the submitted app/app.py (that file is untouched). It only reuses
the same repository layout:

    app/models/     the five saved joblib pipelines
    app/data/       student-mat.csv
    app/metadata/   the two metadata JSON files written by notebooks 03 and 04
    results/        the result CSVs written by notebooks 03 and 04

Run locally:  streamlit run app/bonus_app.py
Deploy:       new Streamlit app, same repository, main file path app/bonus_app.py

Tabs
----
1. What-If Analysis        change the key inputs, run the real saved models, compare
                           the original and the modified prediction, both scenarios.
2. Smart Data Mining       natural-language questions answered by computing over the
   Assistant               project's own data and result files. No external API.
3. How it works            what each answer is computed from, and the limits.
"""

import json
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

try:  # streamlit ships altair; the fallback keeps the app alive if that ever changes
    import altair as alt
except ImportError:  # pragma: no cover
    alt = None

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
META_DIR = BASE_DIR / "metadata"
RESULTS_DIR = BASE_DIR.parent / "results"

# Scenario label -> (risk metadata key, regression metadata key)
SCENARIOS = {
    "A - with previous grades (G1, G2)": ("with_grades", "regression_with_grades"),
    "B - early warning (no grades)": ("early_warning", "regression_early_warning"),
}
# Built by the app itself, exactly as in the notebooks.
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

CLASS_ORDER = ["Low", "Medium", "High"]

DISCLAIMER = (
    "Risk estimates are **not definitive judgments** about a student. They are "
    "statistical estimates from a small survey dataset (395 students, two "
    "Portuguese schools) and must be read together with a teacher's own knowledge "
    "of the student."
)

CAUSATION_NOTE = (
    "**A prediction is not a cause.** These models describe associations in a survey "
    "of 395 students. Moving a slider changes the number the model outputs; it does "
    "not show that changing that factor in real life would produce that change. "
    "Several inputs here are also linked to each other (for example absences, "
    "failures and previous grades), so a single-input change carries the effect of "
    "everything correlated with it."
)

# The inputs the what-if tab exposes. The rest of the profile stays at its
# baseline value, which keeps the demo focused on factors a school can act on.
WHATIF_NUMERIC = ["G1", "G2", "studytime", "failures", "absences", "goout",
                  "Dalc", "Walc", "famrel", "health", "freetime", "traveltime",
                  "Medu", "Fedu"]
WHATIF_CATEGORICAL = ["higher", "internet", "schoolsup", "famsup", "paid", "romantic"]

WHATIF_LABELS = {
    "G1": "First period grade (G1)",
    "G2": "Second period grade (G2)",
    "studytime": "Weekly study time (1 = <2h, 4 = >10h)",
    "failures": "Past class failures",
    "absences": "School absences",
    "goout": "Going out with friends (1-5)",
    "Dalc": "Workday alcohol (1-5)",
    "Walc": "Weekend alcohol (1-5)",
    "famrel": "Family relationship quality (1-5)",
    "health": "Health status (1-5)",
    "freetime": "Free time after school (1-5)",
    "traveltime": "Home to school travel time (1-4)",
    "Medu": "Mother's education (0-4)",
    "Fedu": "Father's education (0-4)",
    "higher": "Wants higher education",
    "internet": "Internet at home",
    "schoolsup": "Extra school support",
    "famsup": "Family educational support",
    "paid": "Paid classes",
    "romantic": "In a romantic relationship",
}

# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_models():
    """The five pipelines saved by notebooks 03 and 04."""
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
    """Students plus the two result tables and the clustering summary."""
    students = pd.read_csv(DATA_DIR / "student-mat.csv", sep=";")
    students["Grade_Category"] = pd.cut(
        students["G3"], bins=[-1, 9, 14, 20], labels=CLASS_ORDER
    ).astype(str)
    cluster_table = pd.read_csv(RESULTS_DIR / "cluster_summary_table.csv")
    reg_summary = pd.read_csv(RESULTS_DIR / "final_regression_summary.csv")
    cluster_summary = pd.read_csv(RESULTS_DIR / "final_clustering_summary.csv")
    return students, cluster_table, reg_summary, cluster_summary


# --------------------------------------------------------------------------- #
# Feature and prediction helpers
# --------------------------------------------------------------------------- #
def input_columns_for(meta):
    """Columns the user fills in: everything except the engineered ones."""
    return [c for c in meta["input_columns"] if c not in ENGINEERED]


def build_record(meta, values):
    """One-row DataFrame in the model's column order, engineered features added."""
    record = dict(values)
    record["Previous_Grades_Avg"] = (record.get("G1", 0) + record.get("G2", 0)) / 2
    record["Parental_Education_Avg"] = (record["Medu"] + record["Fedu"]) / 2
    record["Total_Alcohol"] = record["Dalc"] + record["Walc"]
    return pd.DataFrame([record])[meta["input_columns"]]


def predict_risk(model, row):
    """{class: probability} for one student."""
    proba = model.predict_proba(row)[0]
    return {str(c): float(p) for c, p in zip(model.classes_, proba)}


def top_class(probabilities):
    return max(probabilities, key=probabilities.get)


def predict_grade(model, row):
    """Predicted G3, clipped to the real 0-20 scale like the notebook does."""
    return min(max(float(model.predict(row)[0]), 0.0), 20.0)


def predict_group(model, row, cluster_meta):
    return int(model.predict(row[cluster_meta["input_columns"]])[0])


def predict_all(models, risk_meta, reg_meta, values):
    """Run every saved model for one profile and return both scenarios."""
    out = {}
    for label, (risk_key, reg_key) in SCENARIOS.items():
        rmeta, gmeta = risk_meta[risk_key], reg_meta[reg_key]
        row = build_record(rmeta, values)
        risk_model = models["risk_with_grades"] if risk_key == "with_grades" else models["risk_early"]
        reg_model = models["reg_with_grades"] if reg_key == "regression_with_grades" else models["reg_early"]
        out[label] = {
            "risk": predict_risk(risk_model, row),
            "grade": predict_grade(reg_model, row),
            "rmeta": rmeta,
            "gmeta": gmeta,
        }
    cluster_meta = reg_meta["clustering"]
    row_a = build_record(risk_meta["with_grades"], values)
    out["group"] = predict_group(models["cluster"], row_a, cluster_meta)
    return out


# --------------------------------------------------------------------------- #
# Baseline profile widgets (sidebar)
# --------------------------------------------------------------------------- #
def grouped_columns(columns):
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
    low, high = meta["numeric_ranges"][col]
    low, high = float(low), float(high)
    key = f"base_{col}"
    whole = float(int(low)) == low and float(int(high)) == high
    if whole:
        return int(st.number_input(col, min_value=int(low), max_value=int(high),
                                   step=1, key=key))
    return float(st.number_input(col, min_value=low, max_value=high, step=0.5,
                                 key=key))


def categorical_widget(col, meta):
    return st.selectbox(col, options=meta["categorical_values"][col], key=f"base_{col}")


def ensure_defaults(columns, meta, students):
    """Open on a real student close to the middle of the dataset.

    The first view is then a realistic profile with a non-extreme prediction, which
    makes the comparison easier to read during a demo. Any other student can be
    loaded with the button below.
    """
    previous = (students["G1"] + students["G2"]) / 2
    row = students.iloc[(previous - previous.median()).abs().idxmin()]
    for col in columns:
        key = f"base_{col}"
        if key not in st.session_state:
            value = row[col]
            if isinstance(value, str):
                st.session_state[key] = value
            elif float(int(value)) == float(value):
                st.session_state[key] = int(value)
            else:
                st.session_state[key] = float(value)


def fill_example(columns, students):
    """Load a real student from the dataset into the baseline profile."""
    row = students.sample(1).iloc[0]
    for col in columns:
        value = row[col]
        key = f"base_{col}"
        if isinstance(value, str):
            st.session_state[key] = value
        elif float(int(value)) == float(value):
            st.session_state[key] = int(value)
        else:
            st.session_state[key] = float(value)


def render_baseline_form(columns, meta):
    values = {}
    for label, cols in grouped_columns(columns):
        with st.sidebar.expander(label, expanded=(label == "Academic history")):
            for col in cols:
                if col in meta["categorical_values"]:
                    values[col] = categorical_widget(col, meta)
                else:
                    values[col] = numeric_widget(col, meta)
    return values


def validate(values, meta):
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
    return problems


# --------------------------------------------------------------------------- #
# Tab 1 - What-If Analysis
# --------------------------------------------------------------------------- #
WHATIF_GROUPS = [
    ("Grades (scenario A only)", ["G1", "G2"]),
    ("Study habits and attendance", ["studytime", "failures", "absences", "traveltime", "freetime"]),
    ("Support and plans", ["schoolsup", "paid", "famsup", "higher", "internet"]),
    ("Family and lifestyle", ["Medu", "Fedu", "famrel", "health", "goout", "Dalc", "Walc", "romantic"]),
]


def whatif_controls(values, meta):
    """Interactive controls for the key inputs. Each starts at the baseline value.

    The controls keep their own state, so they are reset whenever the baseline profile
    in the sidebar changes: without that, loading another student would leave a stale
    override sitting on top of a profile the user never chose it for.
    """
    signature = tuple(f"{col}={values[col]}" for col in sorted(values))
    if st.session_state.get("wi_signature") != signature:
        for key in [k for k in st.session_state if str(k).startswith("wi_")]:
            del st.session_state[key]
        st.session_state["wi_signature"] = signature

    modified = dict(values)
    st.write(
        "The **original profile** is the student in the sidebar. Every control below "
        "starts at that student's value, so anything you leave alone stays the same."
    )
    for group_label, cols in WHATIF_GROUPS:
        with st.expander(group_label, expanded=group_label.startswith(("Grades", "Study"))):
            for col in cols:
                label = WHATIF_LABELS.get(col, col)
                baseline = values[col]
                key = f"wi_{col}"
                if key not in st.session_state:
                    st.session_state[key] = baseline
                if col in meta["categorical_values"]:
                    modified[col] = st.selectbox(
                        label, options=meta["categorical_values"][col], key=key,
                        help=f"Original profile: {baseline}")
                else:
                    low, high = meta["numeric_ranges"][col]
                    modified[col] = st.slider(
                        label, min_value=int(low), max_value=int(high), step=1, key=key,
                        help=f"Original profile: {baseline}")
    return modified


def changed_inputs(baseline, modified, meta):
    """Table of only the inputs the user moved."""
    rows = []
    for col in input_columns_for(meta):
        before, after = baseline.get(col), modified.get(col)
        if before != after:
            rows.append({"Input": col, "Original": before, "Modified": after})
    return pd.DataFrame(rows)


def risk_comparison_chart(original_probs, modified_probs):
    """Grouped bars: probability of each risk category, original vs modified."""
    rows = []
    for profile, probs in (("Original", original_probs), ("Modified", modified_probs)):
        for label in CLASS_ORDER:
            rows.append({"Risk category": label, "Profile": profile,
                         "Probability": probs.get(label, 0.0)})
    frame = pd.DataFrame(rows)
    if alt is None:
        table = frame.pivot(index="Risk category", columns="Profile", values="Probability")
        st.bar_chart(table.reindex(CLASS_ORDER), stack=False, height=240)
        return
    chart = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X("Risk category:N", sort=CLASS_ORDER, title=None),
            xOffset=alt.XOffset("Profile:N", sort=["Original", "Modified"]),
            y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), title="Probability",
                    axis=alt.Axis(format="%")),
            color=alt.Color("Profile:N", sort=["Original", "Modified"],
                            scale=alt.Scale(domain=["Original", "Modified"],
                                            range=["#9ecae1", "#08519c"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("Profile:N"), alt.Tooltip("Risk category:N"),
                     alt.Tooltip("Probability:Q", format=".3f")],
        )
        .properties(height=230)
    )
    st.altair_chart(chart, theme="streamlit")


def scenario_card(label, original, modified):
    """Original vs modified for one scenario, side by side."""
    st.markdown(f"#### Scenario {label[0]}: {label.split(' - ')[1]}")
    left, right = st.columns(2)
    with left:
        st.caption("Original profile")
        st.metric("Predicted final grade (G3)", f"{original['grade']:.1f} / 20")
        st.metric("Probability of Low risk", f"{original['risk'].get('Low', 0) * 100:.1f}%")
        st.markdown(f"Predicted risk category: **{top_class(original['risk'])}**")
    with right:
        st.caption("Modified profile")
        grade_delta = modified["grade"] - original["grade"]
        low_delta = (modified["risk"].get("Low", 0) - original["risk"].get("Low", 0)) * 100
        st.metric("Predicted final grade (G3)", f"{modified['grade']:.1f} / 20",
                  delta=f"{grade_delta:+.1f} grade points" if abs(grade_delta) >= 0.05 else None)
        st.metric("Probability of Low risk",
                  f"{modified['risk'].get('Low', 0) * 100:.1f}%",
                  delta=f"{low_delta:+.1f} points" if abs(low_delta) >= 0.05 else None,
                  delta_color="inverse")
        before_class, after_class = top_class(original["risk"]), top_class(modified["risk"])
        if before_class == after_class:
            st.markdown(f"Predicted risk category: **{after_class}** (unchanged)")
        else:
            st.markdown(f"Predicted risk category: **{before_class} -> {after_class}**")

    st.write("**Risk probability by category**")
    risk_comparison_chart(original["risk"], modified["risk"])
    st.caption(
        f"Model: {original['rmeta']['model_name']} (scenario {label[0]}). "
        f"Regression model: {original['gmeta']['model_name']}."
    )


def sensitivity_section(baseline, modified, models, risk_meta, reg_meta):
    st.write("**One-input sensitivity: the model's response curve**")
    st.caption(
        "Everything else is held at the modified profile and one input is swept across its "
        "full range. This is how the model responds, not a measured causal effect. A flat "
        "stretch is a real finding: it means this model barely uses that input, which is "
        "consistent with the weak correlations in the assistant tab."
    )
    numeric_options = [c for c in WHATIF_NUMERIC if c in risk_meta["with_grades"]["numeric_ranges"]]
    default_index = numeric_options.index("G1") if "G1" in numeric_options else 0
    col = st.selectbox("Input to sweep", numeric_options, index=default_index,
                       format_func=lambda c: WHATIF_LABELS.get(c, c), key="sweep_col")
    scenario = st.radio("Scenario for the sweep", list(SCENARIOS), index=0,
                        horizontal=True, key="sweep_scenario")
    risk_key, reg_key = SCENARIOS[scenario]
    rmeta = risk_meta[risk_key]
    if col in ("G1", "G2") and risk_key != "with_grades":
        st.info("G1 and G2 are not inputs of the early-warning models, so the sweep "
                "would be flat. Pick another input or switch to scenario A.")
        return

    low, high = rmeta["numeric_ranges"][col]
    low, high = int(low), int(high)
    span = max(high - low, 1)
    points = sorted({int(round(low + span * i / 11)) for i in range(12)})
    risk_model = models["risk_with_grades"] if risk_key == "with_grades" else models["risk_early"]
    reg_model = models["reg_with_grades"] if reg_key == "regression_with_grades" else models["reg_early"]
    rows = []
    for point in points:
        values = dict(modified)
        values[col] = point
        row = build_record(rmeta, values)
        rows.append({
            col: point,
            "Predicted G3": predict_grade(reg_model, row),
            "Probability of Low risk (%)": predict_risk(risk_model, row).get("Low", 0.0) * 100,
        })
    table = pd.DataFrame(rows).set_index(col)
    left, right = st.columns(2)
    with left:
        st.write("Predicted final grade (G3)")
        st.line_chart(table[["Predicted G3"]], height=240)
    with right:
        st.write("Probability of Low risk (%)")
        st.line_chart(table[["Probability of Low risk (%)"]], height=240)
    st.dataframe(table.round(2))


def whatif_tab(baseline_values, models, risk_meta, reg_meta):
    st.subheader("What-If Analysis")
    st.warning(CAUSATION_NOTE, icon="⚠️")
    rmeta = risk_meta["with_grades"]

    controls, results = st.columns([0.42, 0.58], gap="large")
    with controls:
        modified = whatif_controls(baseline_values, rmeta)

    problems = validate(modified, rmeta)
    with results:
        st.write("**Original profile vs modified profile**")
        if problems:
            st.error("Some inputs are outside the values the models were trained on:")
            for problem in problems:
                st.write("- " + problem)
            return

        original = predict_all(models, risk_meta, reg_meta, baseline_values)
        changed = predict_all(models, risk_meta, reg_meta, modified)
        differences = changed_inputs(baseline_values, modified, rmeta)

        if differences.empty:
            st.info("No input changed yet. Move a slider on the left to build a scenario; "
                    "the comparison appears here as soon as one input differs from the "
                    "original profile.")
        else:
            st.success(f"{len(differences)} input(s) changed. Both scenarios were re-run with "
                       "the real saved models.")

        for label in SCENARIOS:
            scenario_card(label, original[label], changed[label])
            st.divider()

        st.write("**Predicted final grade, original vs modified**")
        grades = pd.DataFrame({
            "Original": [original[label]["grade"] for label in SCENARIOS],
            "Modified": [changed[label]["grade"] for label in SCENARIOS],
        }, index=[f"Scenario {label[0]}" for label in SCENARIOS])
        st.bar_chart(grades, stack=False, height=220)
        st.caption(
            "Scenario B is the early-warning model, which never sees G1 and G2, so a "
            "grades-only change can only move scenario A. Scenario B moves on the other "
            "inputs: attendance, study time, failures, family and lifestyle."
        )

        cluster_meta = reg_meta["clustering"]
        if original["group"] != changed["group"]:
            st.write("**Behaviour group**")
            st.markdown(
                f"The student moves from group "
                f"**{cluster_meta['group_names'][str(original['group'])]}** to "
                f"**{cluster_meta['group_names'][str(changed['group'])]}** (K-Means on behaviour, "
                "family and lifestyle features)."
            )
        else:
            st.caption(f"Behaviour group unchanged: "
                       f"{cluster_meta['group_names'][str(original['group'])]}.")

        st.write("**Inputs you changed**")
        if differences.empty:
            st.write("None yet.")
        else:
            st.dataframe(differences, hide_index=True)

    st.divider()
    sensitivity_section(baseline_values, modified, models, risk_meta, reg_meta)
    st.caption(
        "Every number on this tab comes from the joblib pipelines in `app/models/`, run "
        "on the values shown. Nothing is hard-coded."
    )


# --------------------------------------------------------------------------- #
# Tab 2 - Smart Data Mining Assistant
# --------------------------------------------------------------------------- #
# Everything below is computed from the project's own files: app/data/student-mat.csv,
# results/final_regression_summary.csv, results/cluster_summary_table.csv,
# results/final_clustering_summary.csv and the metadata JSON files. There is no
# external API and no language model: the question is matched to a computation and
# the answer is the result of that computation.

from sklearn.inspection import permutation_importance  # noqa: E402  (sklearn is already required)

NUMERIC_COLUMNS = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures",
                   "famrel", "freetime", "goout", "Dalc", "Walc", "health",
                   "absences", "G1", "G2", "G3"]

CATEGORICAL_COLUMNS = ["school", "sex", "address", "famsize", "Pstatus", "Mjob",
                       "Fjob", "reason", "guardian", "schoolsup", "famsup", "paid",
                       "activities", "nursery", "higher", "internet", "romantic"]

# Longer phrases are matched first and then removed, so "school support" is not
# also read as "school".
PHRASES = [
    ("final grade", ["G3"]), ("final exam", ["G3"]), ("final result", ["G3"]),
    ("grade", ["G3"]), ("grades", ["G3"]), ("g3", ["G3"]), ("marks", ["G3"]),
    ("previous grade", ["G2"]), ("previous grades", ["G2"]),
    ("first period", ["G1"]), ("g1", ["G1"]), ("second period", ["G2"]), ("g2", ["G2"]),
    ("study time", ["studytime"]), ("studytime", ["studytime"]),
    ("study hours", ["studytime"]), ("studying", ["studytime"]), ("study", ["studytime"]),
    ("failures", ["failures"]), ("failure", ["failures"]), ("failed", ["failures"]),
    ("absences", ["absences"]), ("absence", ["absences"]), ("absent", ["absences"]),
    ("attendance", ["absences"]),
    ("going out", ["goout"]), ("go out", ["goout"]), ("social life", ["goout"]),
    ("weekday alcohol", ["Dalc"]), ("workday alcohol", ["Dalc"]), ("dalc", ["Dalc"]),
    ("weekend alcohol", ["Walc"]), ("walc", ["Walc"]), ("alcohol", ["Dalc", "Walc"]),
    ("family relationship", ["famrel"]), ("family relations", ["famrel"]),
    ("famrel", ["famrel"]),
    ("health", ["health"]),
    ("free time", ["freetime"]), ("freetime", ["freetime"]),
    ("travel time", ["traveltime"]), ("traveltime", ["traveltime"]), ("commute", ["traveltime"]),
    ("mother s education", ["Medu"]), ("mother education", ["Medu"]),
    ("mother s job", ["Mjob"]), ("mother job", ["Mjob"]), ("mjob", ["Mjob"]),
    ("father s education", ["Fedu"]), ("father education", ["Fedu"]),
    ("father s job", ["Fjob"]), ("father job", ["Fjob"]), ("fjob", ["Fjob"]),
    ("parental education", ["Medu", "Fedu"]), ("parents education", ["Medu", "Fedu"]),
    ("mother", ["Medu"]), ("father", ["Fedu"]),
    ("school support", ["schoolsup"]), ("schoolsup", ["schoolsup"]),
    ("extra support", ["schoolsup"]), ("extra classes", ["schoolsup"]),
    ("family support", ["famsup"]), ("famsup", ["famsup"]),
    ("paid classes", ["paid"]), ("private classes", ["paid"]), ("private tutoring", ["paid"]),
    ("paid", ["paid"]),
    ("extra curricular", ["activities"]), ("activities", ["activities"]),
    ("nursery", ["nursery"]),
    ("higher education", ["higher"]), ("university", ["higher"]), ("higher", ["higher"]),
    ("internet", ["internet"]),
    ("romantic", ["romantic"]), ("relationship", ["romantic"]),
    ("family size", ["famsize"]), ("famsize", ["famsize"]),
    ("parent status", ["Pstatus"]), ("pstatus", ["Pstatus"]),
    ("guardian", ["guardian"]),
    ("reason for the school", ["reason"]), ("school choice", ["reason"]), ("reason", ["reason"]),
    ("school", ["school"]),
    ("sex", ["sex"]), ("gender", ["sex"]), ("female", ["sex"]), ("male", ["sex"]),
    ("address", ["address"]), ("urban", ["address"]), ("rural", ["address"]),
    ("age", ["age"]),
]

COUNT_WORDS = ["how many", "number of", "count", "share of", "percentage of", "proportion"]
STAT_WORDS = ["average", "mean", "median", "typical", "minimum", "maximum", "highest", "lowest"]
CORRELATION_WORDS = ["correlat", "relationship between", "related to", "relate", "related",
                     "association between", "associated with", "link between"]
MODEL_WORDS = ["rmse", "mae", " r2", "accuracy", "accurate", "classifier", "how well",
               "f1", "recall", "precision", "model", "baseline", "gradient boosting",
               "random forest", "decision tree", "linear regression", "ridge", "lasso"]
IMPORTANCE_WORDS = ["important", "matter most", "influence", "drivers", "which features",
                    "feature importance", "affect the grade", "affects"]
GROUP_WORDS = ["cluster", "group", "segment", "behaviour"]
AT_RISK_WORDS = ["at risk", "at-risk", "low risk", "high risk", "flag"]
CURRENT_WORDS = ["this student", "current student", "the student in the sidebar",
                 "this profile", "baseline student", "the student above"]

CODE_LABELS = {
    "studytime": "1 = under 2 hours a week, 2 = 2 to 5 hours, 3 = 5 to 10 hours, 4 = more than 10 hours.",
    "traveltime": "1 = under 15 minutes, 2 = 15 to 30 minutes, 3 = 30 minutes to 1 hour, 4 = over 1 hour.",
    "Medu": "0 = none, 1 = primary, 2 = 5th to 9th grade, 3 = secondary, 4 = higher education.",
    "Fedu": "0 = none, 1 = primary, 2 = 5th to 9th grade, 3 = secondary, 4 = higher education.",
    "failures": "number of past class failures, 0 to 3.",
    "absences": "number of school absences, 0 to 75.",
}

GT_WORDS = ["more than", "greater than", "above", "over", "at least", "higher than", "exceeds"]
LT_WORDS = ["less than", "below", "under", "fewer than", "at most", "lower than"]


def normalise(text):
    """Lower case, punctuation to spaces, single spaces."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", str(text).lower())
    return " " + re.sub(r"\s+", " ", cleaned).strip() + " "


def columns_mentioned(question):
    """(column, position) pairs for the columns the question names, in order.

    Longer phrases are matched first and their characters are marked as used, so
    "school support" is not also read as "school". Positions let a threshold be
    attached to the column it belongs to ("failures >= 1" is about failures, even
    when the question also says "grade" earlier).
    """
    text = normalise(question)
    taken = [False] * len(text)
    hits = []
    for phrase, cols in sorted(PHRASES, key=lambda item: -len(item[0])):
        pattern = r"\b" + re.escape(phrase) + r"\b"
        for match in re.finditer(pattern, text):
            if any(taken[match.start():match.end()]):
                continue
            for index in range(match.start(), match.end()):
                taken[index] = True
            for col in cols:
                hits.append((match.start(), col))
    hits.sort()
    ordered, seen = [], set()
    for position, col in hits:
        if col not in seen:
            seen.add(col)
            ordered.append((col, position))
    return ordered


def split_columns(mentions):
    """Numeric and categorical columns from a columns_mentioned() result."""
    numeric = [col for col, _ in mentions if col in NUMERIC_COLUMNS]
    categorical = [col for col, _ in mentions if col in CATEGORICAL_COLUMNS]
    return numeric, categorical


def column_for_threshold(mentions, question):
    """The numeric column a stated threshold belongs to: the nearest one before it."""
    text = normalise(question)
    match = re.search(r"\b\d+(?:\.\d+)?\b", text)
    candidates = [(pos, col) for col, pos in mentions if col in NUMERIC_COLUMNS]
    if not candidates:
        return None
    if match is None:
        return candidates[0][1]
    before = [item for item in candidates if item[0] < match.start()]
    return max(before)[1] if before else candidates[0][1]


def first_number(question):
    match = re.search(r"\b(\d+(?:\.\d+)?)\b", normalise(question))
    return float(match.group(1)) if match else None


def comparison(question):
    """('>' or '<', threshold) when the question states a threshold."""
    text = normalise(question)
    number = first_number(question)
    if number is None:
        return None, None
    for word in GT_WORDS:
        if word in text:
            return ">", number
    for word in LT_WORDS:
        if word in text:
            return "<", number
    if ">=" in question:
        return ">=", number
    if "<=" in question:
        return "<=", number
    if ">" in question:
        return ">", number
    if "<" in question:
        return "<", number
    return None, None


def grade_risk_share(frame):
    """Share of a frame that is Low risk (G3 < 10)."""
    if frame.empty:
        return 0.0
    return float((frame["Grade_Category"] == "Low").mean() * 100)


def has_any(text, words):
    return any(word in text for word in words)


def result(answer, table=None, chart=None, source=""):
    return {"answer": answer, "table": table, "chart": chart, "source": source}


DATA_SOURCE = ("Computed from `app/data/student-mat.csv` (395 students) with pandas. "
               "No external API.")
RESULT_SOURCE = ("Computed from the result files in `results/`, written by notebooks 03 "
                 "and 04. No external API.")
MODEL_SOURCE = ("Computed by running the saved pipelines in `app/models/` on the dataset. "
                "No external API.")


# --- handler: dataset overview --------------------------------------------- #
def answer_overview(ctx):
    students = ctx["students"]
    n = len(students)
    mean_g3 = students["G3"].mean()
    median_g3 = students["G3"].median()
    low = int((students["Grade_Category"] == "Low").sum())
    medium = int((students["Grade_Category"] == "Medium").sum())
    high = int((students["Grade_Category"] == "High").sum())
    zero = int((students["G3"] == 0).sum())
    counts = (students["Grade_Category"].value_counts()
              .reindex(CLASS_ORDER).rename("Students").to_frame())
    counts["% of students"] = (counts["Students"] / n * 100).round(1)
    answer = (
        f"The dataset holds **{n} students**, {students.shape[1] - 2} attributes and the "
        f"target G3, from the "
        f"UCI Student Performance survey (Mathematics course). The mean final grade is "
        f"**{mean_g3:.2f} / 20** and the median is {median_g3:.0f}. "
        f"{low} students ({low / n * 100:.1f}%) are in the **Low** risk category (G3 below 10), "
        f"{medium} ({medium / n * 100:.1f}%) are Medium and {high} ({high / n * 100:.1f}%) are High. "
        f"{zero} students have G3 = 0, which the notebook read as students who did not sit the "
        "final exam."
    )
    return result(answer, table=counts.reset_index().rename(columns={"index": "Risk category"}),
                  chart=students["G3"].value_counts().sort_index().rename("Students"),
                  source=DATA_SOURCE)


# --- handler: model performance -------------------------------------------- #
def scenarios_in(question):
    text = normalise(question)
    if "both" in text or "each scenario" in text:
        return ["A", "B"]
    if re.search(r"\bb\b", text) or has_any(text, ["early", "without grades", "no grades",
                                                   "early warning"]):
        return ["B"]
    return ["A"]


def answer_model(question, ctx):
    text = normalise(question)
    letters = scenarios_in(question)
    classifier_words = ["accuracy", "recall", "f1", "classifier", "precision", "balanced",
                        "auc", "risk model", "confusion"]
    if has_any(text, classifier_words):
        rows = []
        for letter in letters:
            key = "with_grades" if letter == "A" else "early_warning"
            meta = ctx["risk_meta"][key]
            row = {"Scenario": letter, "Model": meta["model_name"]}
            row.update({k: round(v, 3) for k, v in meta["test_metrics"].items()})
            rows.append(row)
        table = pd.DataFrame(rows)
        lines = []
        for _, row in table.iterrows():
            lines.append(
                f"**Scenario {row['Scenario']}** uses a **{row['Model']}**. On the held-out test "
                f"set it reaches **accuracy {row['Accuracy']:.3f}**, balanced accuracy "
                f"{row['Balanced Acc']:.3f}, macro F1 {row['Macro F1']:.3f} and recall of "
                f"{row['Low Recall']:.3f} for the Low (at-risk) class.")
        answer = ("\n\n".join(lines) +
                  "\n\nLow recall is the number that matters most here: it is the share of "
                  "genuinely at-risk students the model catches, and missing an at-risk student "
                  "is the costliest error a risk system can make.")
        return result(answer, table=table, source=RESULT_SOURCE)

    rows = []
    for letter in letters:
        subset = ctx["reg_summary"][ctx["reg_summary"]["Scenario"] == letter].copy()
        subset["Model"] = subset["Model"].str.replace("Baseline: ", "", regex=False)
        for _, row in subset.iterrows():
            rows.append({"Scenario": letter, "Model": row["Model"],
                         "MAE": row["MAE"], "RMSE": row["RMSE"], "R2": row["R2"],
                         "Within +-1": row["Within \u00b11"], "Within +-2": row["Within \u00b12"],
                         "Selected": row["Selected"] if isinstance(row["Selected"], str) else ""})
    table = pd.DataFrame(rows).sort_values(["Scenario", "RMSE"])
    lines = []
    for letter in letters:
        sub = table[table["Scenario"] == letter]
        best_test = sub.loc[sub["RMSE"].idxmin()]
        selected = sub[sub["Selected"] == "BEST"]
        chosen = selected.iloc[0] if not selected.empty else best_test
        mean_baseline = sub[sub["Model"] == "Mean"]
        baseline_text = ""
        if not mean_baseline.empty:
            baseline_text = (f" The mean baseline scores RMSE {mean_baseline.iloc[0]['RMSE']:.3f}, "
                             f"so it cuts the error by "
                             f"{(1 - chosen['RMSE'] / mean_baseline.iloc[0]['RMSE']) * 100:.0f}%.")
        ranking = ""
        if best_test["Model"] != chosen["Model"]:
            ranking = (f" The lowest test RMSE belongs to {best_test['Model']} "
                       f"({best_test['RMSE']:.3f}), which the notebook did not select: model "
                       "choice used cross-validation on the training data only, never the test "
                       "score.")
        lines.append(
            f"**Scenario {letter}:** the selected model is **{chosen['Model']}** with test RMSE "
            f"{chosen['RMSE']:.3f} grade points, MAE {chosen['MAE']:.3f} and R2 "
            f"{chosen['R2']:.3f}.{baseline_text}{ranking}")
    answer = ("These are the held-out test-set results from notebook 04; the model in each "
              "scenario was chosen by cross-validation on the training data, never by the "
              "test score.\n\n" + "\n\n".join(lines))
    chart = table.pivot(index="Model", columns="Scenario", values="RMSE")
    return result(answer, table=table, chart=chart, source=RESULT_SOURCE)


# --- handler: behaviour groups --------------------------------------------- #
def answer_cluster(question, ctx):
    text = normalise(question)
    cluster_meta = ctx["reg_meta"]["clustering"]
    table = ctx["cluster_table"].copy()
    names = cluster_meta["group_names"]

    match = re.search(r"group\s*(\d)", text) or re.search(r"\bg(\d)\b", text)
    if match:
        group = int(match.group(1))
        row = table[table["Group"] == group]
        if row.empty:
            return result(f"There is no group {group}: the clustering has "
                          f"{len(table)} groups, numbered 0 to {len(table) - 1}.")
        row = row.iloc[0]
        description = cluster_meta["group_descriptions"][str(group)]
        answer = (
            f"**{names[str(group)]}** holds {int(row['Students'])} students "
            f"({row['% of Students']:.1f}% of the dataset). Mean final grade "
            f"**{row['Mean G3']:.2f} / 20**, {row['% Low']:.1f}% of them are in the Low risk "
            f"category and {row['% High']:.1f}% in High. Mean previous failures "
            f"{row['Mean Failures']:.2f}, mean absences {row['Mean Absences']:.1f}.\n\n"
            f"Compared with the average student this group is higher on "
            f"{', '.join(description['higher_than_average']) or 'nothing'} and lower on "
            f"{', '.join(description['lower_than_average']) or 'nothing'}.\n\n"
            f"It ranks {int(row['Risk Rank (1 = highest % Low)'])} of {len(table)} by share of "
            "at-risk students."
        )
        keys = ["Group", "Name", "Students", "% of Students", "Mean G1", "Mean G2", "Mean G3",
                "% Low", "% Medium", "% High", "Mean Failures", "Mean Absences",
                "Mean Study Time", "Mean Going Out", "Risk Rank (1 = highest % Low)"]
        return result(answer, table=row[keys].to_frame().T, source=RESULT_SOURCE)

    ordered = table.sort_values("% Low", ascending=False)
    worst, best = ordered.iloc[0], ordered.iloc[-1]
    lowest_grade = table.sort_values("Mean G3").iloc[0]
    highest_grade = table.sort_values("Mean G3").iloc[-1]
    answer = (
        f"K-Means produced **{len(table)} behaviour groups** from {len(cluster_meta['input_columns'])} "
        f"behaviour, family and lifestyle features (grades were left out of the clustering). "
        f"**{worst['Name']}** has the largest share of at-risk students at {worst['% Low']:.1f}%, "
        f"and **{best['Name']}** the smallest at {best['% Low']:.1f}%.\n\n"
        f"The lowest mean final grade is in **{lowest_grade['Name']}** "
        f"({lowest_grade['Mean G3']:.2f} / 20) and the highest in "
        f"**{highest_grade['Name']}** ({highest_grade['Mean G3']:.2f} / 20).\n\n"
        f"The groups are weakly separated (silhouette "
        f"{cluster_meta['silhouette']:.3f}), so read them as segments of a continuum rather "
        "than as natural categories."
    )
    display = table[["Group", "Name", "Students", "% of Students", "Mean G3", "% Low",
                     "% High", "Mean Failures", "Mean Absences",
                     "Risk Rank (1 = highest % Low)"]]
    chart = table.set_index("Name")[["Mean G3"]]
    return result(answer, table=display, chart=chart, source=RESULT_SOURCE)


# --- model-driven answers (run the saved pipelines over the dataset) -------- #
def feature_frame(students):
    """Every model input for every student, engineered features included."""
    frame = students.drop(columns=["G3", "Grade_Category"]).copy()
    frame["Previous_Grades_Avg"] = (frame["G1"] + frame["G2"]) / 2
    frame["Parental_Education_Avg"] = (frame["Medu"] + frame["Fedu"]) / 2
    frame["Total_Alcohol"] = frame["Dalc"] + frame["Walc"]
    return frame


@st.cache_data(show_spinner=False)
def importance_table(scenario_letter):
    """Permutation importance of the risk classifier, measured on the dataset."""
    models = load_models()
    risk_meta, _ = load_metadata()
    students, _, _, _ = load_data()
    key = "with_grades" if scenario_letter == "A" else "early_warning"
    meta = risk_meta[key]
    pipeline = models["risk_with_grades"] if key == "with_grades" else models["risk_early"]
    frame = feature_frame(students)[meta["input_columns"]]
    target = students["Grade_Category"]
    log_loss_scores = permutation_importance(pipeline, frame, target, n_repeats=5,
                                             random_state=42, scoring="neg_log_loss")
    accuracy_scores = permutation_importance(pipeline, frame, target, n_repeats=5,
                                             random_state=42, scoring="accuracy")
    table = pd.DataFrame({
        "Input": frame.columns,
        "Worse log loss when shuffled": log_loss_scores.importances_mean,
        "Accuracy lost when shuffled (points)": accuracy_scores.importances_mean * 100,
    })
    return table.sort_values("Worse log loss when shuffled", ascending=False)


@st.cache_data(show_spinner=False)
def scored_students(scenario_letter):
    """Every student scored by the risk classifier: P(Low) and the predicted class."""
    models = load_models()
    risk_meta, _ = load_metadata()
    students, _, _, _ = load_data()
    key = "with_grades" if scenario_letter == "A" else "early_warning"
    meta = risk_meta[key]
    pipeline = models["risk_with_grades"] if key == "with_grades" else models["risk_early"]
    frame = feature_frame(students)[meta["input_columns"]]
    proba = pipeline.predict_proba(frame)
    low = proba[:, list(pipeline.classes_).index("Low")]
    scored = students.copy()
    scored["P(Low risk)"] = (low * 100).round(1)
    scored["Predicted risk"] = pipeline.predict(frame)
    return scored


def answer_importance(question, ctx):
    letter = scenarios_in(question)[0]
    full = importance_table(letter)
    table = full.head(8)
    top = table.iloc[0]
    next_three = ", ".join(
        f"{row['Input']} (+{row['Worse log loss when shuffled']:.3f})"
        for _, row in table.iloc[1:4].iterrows())
    answer = (
        f"Measured by shuffling one input at a time and re-scoring all 395 students with the "
        f"scenario {letter} risk classifier, the input it leans on most is **{top['Input']}**: "
        f"shuffling it makes the model's log loss worse by {top['Worse log loss when shuffled']:.3f} "
        f"and costs {top['Accuracy lost when shuffled (points)']:.1f} percentage points of "
        f"accuracy. The next three are {next_three} (log-loss increase in brackets).\n\n"
        "Log loss ranks the inputs because accuracy is too coarse for a small, shallow model: "
        "one wrong student can leave accuracy unchanged. Permutation importance describes what "
        "the fitted model leans on, not what would change a student's grade in real life."
    )
    return result(answer, table=table.round(3), source=MODEL_SOURCE)


def answer_at_risk_list(question, ctx):
    letter = scenarios_in(question)[0]
    scored = scored_students(letter)
    flagged = int((scored["Predicted risk"] == "Low").sum())
    top = scored.sort_values("P(Low risk)", ascending=False).head(10)
    columns = ["school", "sex", "age", "G1", "G2", "absences", "failures",
               "P(Low risk)", "Predicted risk", "G3"]
    answer = (
        f"The scenario {letter} classifier flags **{flagged} of 395 students** "
        f"({flagged / 395 * 100:.1f}%) as Low risk. The ten it is most confident about are in "
        "the table, with their real G3 shown only for checking: a prediction is made without "
        "seeing G3, which is the whole point of a risk model.\n\n"
        "The classifier was trained on 80% of these students, so its scores on those rows are "
        "optimistic; the honest accuracy figure is the held-out test accuracy from the "
        "metadata file."
    )
    return result(answer, table=top[columns].reset_index(drop=True), source=MODEL_SOURCE)


def answer_current_student(ctx):
    current = ctx.get("current")
    if not current:
        return None
    parts = []
    for label in SCENARIOS:
        data = current[label]
        parts.append(
            f"**Scenario {label[0]}** ({data['rmeta']['model_name']} for risk, "
            f"{data['gmeta']['model_name']} for the grade): predicted G3 "
            f"{data['grade']:.1f} / 20, risk category **{top_class(data['risk'])}**, "
            f"Low-risk probability {data['risk'].get('Low', 0) * 100:.1f}%.")
    cluster_meta = ctx["reg_meta"]["clustering"]
    group = current["group"]
    answer = ("For the student currently loaded in the sidebar:\n\n" + "\n\n".join(parts)
              + f"\n\nBehaviour group: **{cluster_meta['group_names'][str(group)]}** "
              f"({cluster_meta['group_outcomes'][str(group)]['Students']:.0f} students in the "
              "dataset share this group).")
    return result(answer, source=MODEL_SOURCE)


# --- computed answers over the dataset ------------------------------------- #
def answer_correlation(question, ctx, numeric, categorical):
    students = ctx["students"]
    if len(numeric) >= 2:
        left, right = numeric[0], numeric[1]
        r = students[left].corr(students[right])
        strength = ("very weak" if abs(r) < 0.2 else "weak" if abs(r) < 0.4 else
                    "moderate" if abs(r) < 0.6 else "strong")
        direction = "positive" if r > 0 else "negative"
        table = pd.DataFrame({"Statistic": ["Pearson r", "Students used"],
                              "Value": [round(float(r), 3), len(students)]})
        answer = (
            f"The Pearson correlation between **{left}** and **{right}** is **{r:.3f}**, a "
            f"{strength} {direction} linear relationship across all 395 students. "
            f"R2 = {r ** 2:.3f}, so {left} explains about {abs(r ** 2) * 100:.1f}% of the "
            f"variance in {right}.\n\nCorrelation is not causation: both variables can move "
            "together because of something else."
        )
        return result(answer, table=table, source=DATA_SOURCE)

    if numeric and categorical:
        return answer_groupby(question, ctx, numeric, categorical)
    return None


def answer_groupby(question, ctx, numeric, categorical):
    students = ctx["students"]
    target, by = numeric[0], categorical[0]
    frame = students.assign(Low_risk=(students["Grade_Category"] == "Low").astype(float))
    grouped = frame.groupby(by).agg(
        Students=(target, "count"),
        Mean=(target, "mean"),
        Median=(target, "median"),
        Low_risk_share=("Low_risk", "mean"),
    )
    grouped["Low_risk_share"] = (grouped["Low_risk_share"] * 100).round(1)
    grouped = grouped.rename(columns={"Mean": f"Mean {target}", "Median": f"Median {target}",
                                      "Low_risk_share": "% Low risk"}).round(2)
    ordered = grouped.sort_values(f"Mean {target}")
    low_row, high_row = ordered.iloc[0], ordered.iloc[-1]
    spread = high_row[f"Mean {target}"] - low_row[f"Mean {target}"]
    answer = (
        f"Grouping all 395 students by **{by}**, the lowest mean {target} is "
        f"**{low_row[f'Mean {target}']:.2f}** for {by} = {ordered.index[0]} and the highest is "
        f"**{high_row[f'Mean {target}']:.2f}** for {by} = {ordered.index[-1]}, a gap of "
        f"{spread:.2f}.\n\nThe share of at-risk (Low) students ranges from "
        f"{ordered['% Low risk'].min():.1f}% to {ordered['% Low risk'].max():.1f}% across the "
        "groups. These are descriptive averages for this survey sample, not the effect of "
        f"changing {by}."
    )
    if by in CODE_LABELS:
        answer += "\n\nCodes: " + CODE_LABELS[by]
    return result(answer, table=grouped.reset_index(),
                  chart=grouped[[f"Mean {target}"]], source=DATA_SOURCE)


def categorical_value_filter(question):
    """(column, value) when the question names a category such as 'female students'."""
    text = normalise(question)
    checks = [
        ("female", "sex", "F"), ("girls", "sex", "F"), ("women", "sex", "F"),
        ("male", "sex", "M"), ("boys", "sex", "M"), ("men", "sex", "M"),
        ("urban", "address", "U"), ("rural", "address", "R"),
        (" gp ", "school", "GP"), (" ms ", "school", "MS"),
        ("school support", "schoolsup", "yes"), ("paid classes", "paid", "yes"),
        ("family support", "famsup", "yes"), ("internet at home", "internet", "yes"),
        ("higher education", "higher", "yes"), ("romantic relationship", "romantic", "yes"),
    ]
    for word, col, value in checks:
        if word.strip() and word in text:
            return col, value
    return None


def answer_filter(question, ctx, numeric, categorical, mentions=None):
    students = ctx["students"]
    op, threshold = comparison(question)
    col = column_for_threshold(mentions or [], question) if mentions else (numeric[0] if numeric else None)
    if col and op:
        mask = {
            ">": students[col] > threshold,
            ">=": students[col] >= threshold,
            "<": students[col] < threshold,
            "<=": students[col] <= threshold,
        }[op]
        label = f"{col} {op} {threshold:g}"
    else:
        found = categorical_value_filter(question)
        if not found:
            return None
        cat_col, value = found
        mask = students[cat_col] == value
        label = f"{cat_col} = {value}"

    subset, rest = students[mask], students[~mask]
    if subset.empty:
        return result(f"No student in the dataset matches **{label}**, so there is nothing "
                      "to report.")
    table = pd.DataFrame({
        "Group": [label, "all other students"],
        "Students": [len(subset), len(rest)],
        "Mean G3": [round(subset["G3"].mean(), 2), round(rest["G3"].mean(), 2)],
        "% Low risk": [round(grade_risk_share(subset), 1), round(grade_risk_share(rest), 1)],
        "% High risk": [round(float((subset["Grade_Category"] == "High").mean() * 100), 1),
                        round(float((rest["Grade_Category"] == "High").mean() * 100), 1)],
    })
    answer = (
        f"**{len(subset)} students** ({len(subset) / len(students) * 100:.1f}% of the dataset) "
        f"match **{label}**. Their mean final grade is **{subset['G3'].mean():.2f} / 20** "
        f"against {rest['G3'].mean():.2f} for everyone else, and "
        f"{grade_risk_share(subset):.1f}% of them are in the Low risk category against "
        f"{grade_risk_share(rest):.1f}% of the rest."
    )
    return result(answer, table=table, source=DATA_SOURCE)


def answer_at_risk_share(question, ctx, numeric, categorical):
    students = ctx["students"]
    if categorical:
        return answer_groupby(question, ctx, ["G3"], categorical)
    low = int((students["Grade_Category"] == "Low").sum())
    table = pd.DataFrame({
        "Risk category": CLASS_ORDER,
        "Students": [int((students["Grade_Category"] == label).sum()) for label in CLASS_ORDER],
    })
    table["% of students"] = (table["Students"] / len(students) * 100).round(1)
    answer = (
        f"**{low} of {len(students)} students** ({low / len(students) * 100:.1f}%) are in the "
        "Low risk category, which the project defines as a final grade below 10. Medium is "
        "10 to 14 and High is 15 to 20."
    )
    return result(answer, table=table, chart=table.set_index("Risk category")[["Students"]],
                  source=DATA_SOURCE)


def answer_counts(question, ctx, categorical):
    students = ctx["students"]
    by = categorical[0]
    counts = students.groupby(by).size().rename("Students").to_frame()
    counts["% of students"] = (counts["Students"] / len(students) * 100).round(1)
    counts["Mean G3"] = students.groupby(by)["G3"].mean().round(2)
    biggest = counts["Students"].idxmax()
    answer = (
        f"Counting all 395 students by **{by}**: the largest group is **{by} = {biggest}** with "
        f"{int(counts.loc[biggest, 'Students'])} students "
        f"({counts.loc[biggest, '% of students']:.1f}%), the smallest is "
        f"{counts['Students'].idxmin()} with {int(counts['Students'].min())}."
    )
    return result(answer, table=counts.reset_index(),
                  chart=counts[["Students"]], source=DATA_SOURCE)


def answer_single_stat(question, ctx, numeric):
    students = ctx["students"]
    col = numeric[0]
    text = normalise(question)
    if "median" in text:
        value, label = students[col].median(), "median"
    elif "minimum" in text or "lowest" in text:
        value, label = students[col].min(), "minimum"
    elif "maximum" in text or "highest" in text:
        value, label = students[col].max(), "maximum"
    else:
        value, label = students[col].mean(), "mean"
    extra = ""
    if col == "G3":
        extra = (f" {grade_risk_share(students):.1f}% of students fall below the pass mark "
                 f"of 10.")
    table = pd.DataFrame({
        "Statistic": ["mean", "median", "minimum", "maximum", "students"],
        "Value": [round(float(students[col].mean()), 2), round(float(students[col].median()), 2),
                  round(float(students[col].min()), 2), round(float(students[col].max()), 2),
                  len(students)],
    })
    answer = f"The {label} **{col}** across all 395 students is **{value:.2f}**.{extra}"
    return result(answer, table=table, source=DATA_SOURCE)


def answer_pass_rate(ctx):
    students = ctx["students"]
    passed = int((students["G3"] >= 10).sum())
    table = pd.DataFrame({"Outcome": ["Passed (G3 >= 10)", "Below 10"],
                          "Students": [passed, len(students) - passed]})
    table["% of students"] = (table["Students"] / len(students) * 100).round(1)
    answer = (
        f"**{passed} of {len(students)} students** ({passed / len(students) * 100:.1f}%) scored "
        f"10 or more on the final grade, and {len(students) - passed} "
        f"({(len(students) - passed) / len(students) * 100:.1f}%) scored below 10."
    )
    return result(answer, table=table, source=DATA_SOURCE)


CAPABILITIES = [
    "the dataset: size, grade distribution, pass rate, share at risk",
    "any input grouped by any category, for example mean grade by study time",
    "students matching a condition, for example absences above 10",
    "correlations between two numeric inputs",
    "the behaviour groups: sizes, mean grades, risk share, what defines each group",
    "the model results: RMSE, MAE, R2, accuracy, recall, best model per scenario",
    "which inputs the risk classifier relies on most",
    "which students the classifier flags as most at risk",
    "the student currently loaded in the sidebar",
]


def answer_question(question, ctx):
    text = normalise(question)
    if not text.strip():
        return None
    mentions = columns_mentioned(question)
    numeric, categorical = split_columns(mentions)

    if has_any(text, CURRENT_WORDS):
        answer = answer_current_student(ctx)
        if answer:
            return answer
    if has_any(text, GROUP_WORDS) or re.search(r"\bgroup\b", text):
        return answer_cluster(question, ctx)
    if has_any(text, IMPORTANCE_WORDS) and not has_any(text, ["grade by", "average grade by"]):
        return answer_importance(question, ctx)
    if has_any(text, MODEL_WORDS) and not (numeric and categorical):
        return answer_model(question, ctx)
    if has_any(text, AT_RISK_WORDS):
        if has_any(text, ["most", "top", "highest", "who", "flag", "list", "which students"]):
            return answer_at_risk_list(question, ctx)
        return answer_at_risk_share(question, ctx, numeric, categorical)
    if has_any(text, CORRELATION_WORDS):
        answer = answer_correlation(question, ctx, numeric, categorical)
        if answer:
            return answer
    if "pass" in text or "fail the" in text:
        return answer_pass_rate(ctx)
    if (numeric and comparison(question)[1] is not None) or categorical_value_filter(question):
        answer = answer_filter(question, ctx, numeric, categorical, mentions)
        if answer:
            return answer
    if len(numeric) >= 2 and " by " in text:
        return answer_groupby(question, ctx, numeric[:1], numeric[1:2])
    if numeric and categorical:
        return answer_groupby(question, ctx, numeric, categorical)
    if categorical and has_any(text, COUNT_WORDS):
        return answer_counts(question, ctx, categorical)
    if numeric:
        return answer_single_stat(question, ctx, numeric)
    if has_any(text, ["student", "dataset", "data", "how many", "describe", "overview",
                      "distribution", "average"]):
        return answer_overview(ctx)
    return result(
        "I could not match that question to one of the computations I can run. I answer from "
        "the project's own data and result files, so I only respond to questions about the "
        "dataset, the mined groups, the models and the student in the sidebar.\n\nI can answer "
        "about:\n\n" + "\n".join(f"- {item}" for item in CAPABILITIES)
    )


# --------------------------------------------------------------------------- #
# Assistant tab UI
# --------------------------------------------------------------------------- #
EXAMPLE_QUESTIONS = [
    "How many students are in the Low risk category?",
    "Which group has the lowest mean final grade?",
    "Average final grade by study time",
    "Which model has the lowest RMSE in scenario B?",
    "Students with absences above 10",
    "Correlation between absences and the final grade",
    "Which inputs matter most to the risk classifier?",
    "What does the model predict for this student?",
    "How many students pass?",
]


def _set_question(text):
    st.session_state["assistant_question"] = text


def render_answer(answer):
    st.markdown(answer["answer"])
    table = answer.get("table")
    if table is not None and len(table):
        st.dataframe(table, hide_index=True)
    chart = answer.get("chart")
    if chart is not None and len(chart):
        st.bar_chart(chart, height=260)
    if answer.get("source"):
        st.caption("Source: " + answer["source"])


def assistant_tab(ctx):
    st.subheader("Smart Data Mining Assistant")
    st.caption(
        "Ask about the dataset, the mined behaviour groups, the model results or the student "
        "loaded in the sidebar. Each question is matched to a computation over the project's "
        "own files, and the answer is that computation's output: no external API, no generated "
        "numbers."
    )

    st.write("**Example questions**")
    for row_start in range(0, len(EXAMPLE_QUESTIONS), 3):
        columns = st.columns(3)
        for column, question in zip(columns, EXAMPLE_QUESTIONS[row_start:row_start + 3]):
            with column:
                st.button(question, key=f"example_{question}", on_click=_set_question,
                          args=(question,))

    question = st.text_input(
        "Your question", key="assistant_question",
        placeholder="e.g. which behaviour group has the lowest mean final grade?")
    if question and question.strip():
        answer = answer_question(question, ctx)
        if answer:
            st.divider()
            render_answer(answer)
    else:
        st.info("Type a question or press one of the examples above.")

    with st.expander("What can I ask?"):
        st.write("The assistant answers questions about:")
        for item in CAPABILITIES:
            st.write("- " + item)
        st.caption(
            "It is a rule-based assistant over the project's own files, so it does not answer "
            "questions outside this project. Numbers come from `app/data/student-mat.csv`, "
            "`results/*.csv`, the metadata JSON files, or from running the saved models."
        )


# --------------------------------------------------------------------------- #
# Tab 3 - how it works
# --------------------------------------------------------------------------- #
def how_it_works_tab(risk_meta, reg_meta, reg_summary, cluster_summary):
    st.subheader("How the bonus features work")
    st.write(
        "This app is a second, separate Streamlit app. The submitted `app/app.py` is untouched "
        "and nothing is imported from it; this file reuses only the repository layout, the "
        "saved models, the metadata and the result files."
    )

    st.write("**What-If Analysis**")
    st.write(
        "- The original profile is the student in the sidebar, and every what-if control starts "
        "at that student's value.\n"
        "- Both scenarios are re-run with the real saved pipelines: the risk classifier "
        "(`risk_classifier_*.joblib`), the grade regressor (`grade_regressor_*.joblib`) and the "
        "K-Means behaviour pipeline (`behaviour_cluster_pipeline.joblib`).\n"
        "- The comparison shows the original and modified prediction side by side, the risk "
        "probability by category, the predicted grade and any change of behaviour group.\n"
        "- The sensitivity chart sweeps one input across its full training range to show the "
        "model's response curve."
    )
    st.warning(CAUSATION_NOTE, icon="⚠️")

    st.write("**Smart Data Mining Assistant**")
    st.write(
        "- The question is normalised and matched to an intent: dataset statistics, a grouping, "
        "a filter, a correlation, the behaviour groups, the model results, permutation "
        "importance, or the students the classifier flags.\n"
        "- The answer is computed at question time with pandas over the project files, then "
        "shown with the table or chart it came from and a source line.\n"
        "- No external API and no language model is used, so an answer cannot be invented: if "
        "the question does not match a computation, the assistant says so."
    )

    st.write("**Where the numbers come from**")
    files = pd.DataFrame([
        {"File": "app/data/student-mat.csv", "Used for": "all dataset statistics, groupings, "
                                                          "filters and correlations"},
        {"File": "app/models/*.joblib", "Used for": "every prediction, the sensitivity sweep, "
                                                    "permutation importance and the flagged "
                                                    "students"},
        {"File": "app/metadata/*.json", "Used for": "input columns, training ranges, categories, "
                                                    "model names and test metrics"},
        {"File": "results/final_regression_summary.csv", "Used for": "regression model comparison "
                                                                    "(MAE, RMSE, R2, within +-1/+-2)"},
        {"File": "results/cluster_summary_table.csv", "Used for": "behaviour group profiles"},
        {"File": "results/final_clustering_summary.csv", "Used for": "clustering quality metrics"},
    ])
    st.dataframe(files, hide_index=True)

    st.write("**Model results this app reports**")
    rows = []
    for letter, key in (("A", "with_grades"), ("B", "early_warning")):
        meta = risk_meta[key]
        rows.append({"Scenario": letter, "Risk model": meta["model_name"],
                     "Accuracy": round(meta["test_metrics"]["Accuracy"], 3),
                     "Macro F1": round(meta["test_metrics"]["Macro F1"], 3),
                     "Low recall": round(meta["test_metrics"]["Low Recall"], 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.dataframe(reg_summary, hide_index=True)
    st.caption("Clustering quality: " + ", ".join(
        f"{row['Metric']} {row['Value']}" for _, row in cluster_summary.iterrows()))

    st.write("**Limits worth stating in the demo**")
    st.write(
        "- 395 students from two Portuguese schools, so nothing here generalises to other "
        "schools without re-training.\n"
        "- The groups are weakly separated (silhouette "
        f"{reg_meta['clustering']['silhouette']:.3f}): segments of a continuum, not natural "
        "categories.\n"
        "- Scenario B (no grades) is much weaker than scenario A, so its predictions are a "
        "rough indication only.\n"
        "- A prediction is not a cause, and the assistant reports associations, not effects."
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(page_title="AIE323 bonus - What-If and Assistant",
                       page_icon="🧪", layout="wide")
    st.title("Bonus: What-If Analysis and Smart Data Mining Assistant")
    st.caption("AIE323 Data Mining final project - bonus app. Same repository, same saved "
               "models, second Streamlit app (main file `app/bonus_app.py`).")
    st.info(DISCLAIMER)

    models = load_models()
    risk_meta, reg_meta = load_metadata()
    students, cluster_table, reg_summary, cluster_summary = load_data()

    st.sidebar.header("Original student profile")
    st.sidebar.caption(
        "This is the student the What-If tab starts from, and the student the assistant "
        "reports on when you ask about it."
    )
    columns = input_columns_for(risk_meta["with_grades"])
    st.sidebar.button("Fill with a random student from the dataset",
                      on_click=fill_example, args=(columns, students),
                      help="Loads a real student so the comparison starts from a real profile.")
    ensure_defaults(columns, risk_meta["with_grades"], students)
    values = render_baseline_form(columns, risk_meta["with_grades"])

    problems = validate(values, risk_meta["with_grades"])
    if problems:
        st.sidebar.error("Some sidebar inputs are outside the training ranges.")

    ctx = {
        "students": students,
        "cluster_table": cluster_table,
        "reg_summary": reg_summary,
        "cluster_summary": cluster_summary,
        "risk_meta": risk_meta,
        "reg_meta": reg_meta,
        "models": models,
        "current": None,
    }
    if not problems:
        ctx["current"] = predict_all(models, risk_meta, reg_meta, values)

    tab_whatif, tab_assistant, tab_how = st.tabs(
        ["What-If Analysis", "Smart Data Mining Assistant", "How it works"])

    with tab_whatif:
        if problems:
            st.error("Fix the sidebar inputs first: " + "; ".join(problems))
        else:
            whatif_tab(values, models, risk_meta, reg_meta)
    with tab_assistant:
        assistant_tab(ctx)
    with tab_how:
        how_it_works_tab(risk_meta, reg_meta, reg_summary, cluster_summary)


if __name__ == "__main__":
    main()
