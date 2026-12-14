import json
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"

cluster_model = joblib.load(MODELS_DIR / "behaviour_cluster_pipeline.joblib")
regressor_early = joblib.load(MODELS_DIR / "grade_regressor_early_warning.joblib")
regressor_grades = joblib.load(MODELS_DIR / "grade_regressor_with_grades.joblib")
risk_early = joblib.load(MODELS_DIR / "risk_classifier_early_warning.joblib")
risk_grades = joblib.load(MODELS_DIR / "risk_classifier_with_grades.joblib")

df = pd.read_csv(BASE_DIR / "data" / "student-mat.csv")

with open(BASE_DIR / "metadata" / "risk_classifier_metadata.json") as f:
    risk_meta = json.load(f)