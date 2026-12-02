import joblib
import pandas as pd
from functools import lru_cache

from predictive_maintenance.data.input_validation import validate_machine_input
from predictive_maintenance.anomaly.detector import (
    ANOMALY_MODEL_PATH,
    ANOMALY_PREPROCESSOR_PATH,
)
from predictive_maintenance.features.preprocessing import FEATURE_COLUMNS


@lru_cache(maxsize=1)
def load_anomaly_model():
    if not ANOMALY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Anomaly model not found: {ANOMALY_MODEL_PATH}"
        )

    return joblib.load(ANOMALY_MODEL_PATH)


@lru_cache(maxsize=1)
def load_anomaly_preprocessor():
    if not ANOMALY_PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Anomaly preprocessor not found: {ANOMALY_PREPROCESSOR_PATH}"
        )

    return joblib.load(ANOMALY_PREPROCESSOR_PATH)


def predict_anomaly(machine_data: dict) -> dict:
    validate_machine_input(machine_data)

    model = load_anomaly_model()
    preprocessor = load_anomaly_preprocessor()

    input_data = pd.DataFrame([machine_data])
    input_data = input_data[FEATURE_COLUMNS]

    transformed_data = preprocessor.transform(input_data)

    prediction = model.predict(transformed_data)[0]
    anomaly_score = model.decision_function(transformed_data)[0]

    is_anomaly = prediction == -1

    return {
        "is_anomaly": bool(is_anomaly),
        "anomaly_score": float(anomaly_score),
    }