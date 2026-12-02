from pathlib import Path

import joblib
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split

from predictive_maintenance.data.loader import load_dataset
from predictive_maintenance.data.validation import validate_dataset
from predictive_maintenance.models.metadata import ANOMALY_CONTAMINATION
from predictive_maintenance.features.preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "models"

ANOMALY_MODEL_PATH = MODEL_DIR / "anomaly_model.joblib"
ANOMALY_PREPROCESSOR_PATH = MODEL_DIR / "anomaly_preprocessor.joblib"

RANDOM_STATE = 42


def train_anomaly_detector():
    df = load_dataset()
    validate_dataset(df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train)

    model = IsolationForest(
        n_estimators=300,
        contamination=ANOMALY_CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train_transformed)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, ANOMALY_MODEL_PATH)
    joblib.dump(preprocessor, ANOMALY_PREPROCESSOR_PATH)

    return model, preprocessor