from pathlib import Path

from predictive_maintenance.data.loader import load_dataset
from predictive_maintenance.data.validation import validate_dataset
from predictive_maintenance.models.failure_model import build_failure_model
from predictive_maintenance.features.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "failure_model.joblib"


def train_failure_model():
    df = load_dataset()
    validate_dataset(df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    model = build_failure_model()
    model.fit(X, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    import joblib
    joblib.dump(model, MODEL_PATH)

    return model, MODEL_PATH