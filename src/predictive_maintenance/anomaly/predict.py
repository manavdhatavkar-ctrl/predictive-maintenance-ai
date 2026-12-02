import joblib
import pandas as pd

from predictive_maintenance.anomaly.detector import (
    ANOMALY_MODEL_PATH,
    ANOMALY_PREPROCESSOR_PATH,
)
from predictive_maintenance.features.preprocessing import FEATURE_COLUMNS


def predict_anomaly(machine_data: dict) -> dict:
    model = joblib.load(ANOMALY_MODEL_PATH)
    preprocessor = joblib.load(ANOMALY_PREPROCESSOR_PATH)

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