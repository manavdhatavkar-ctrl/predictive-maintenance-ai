MODEL_VERSION = "1.0.0"

FAILURE_THRESHOLD = 0.30

ANOMALY_CONTAMINATION = 0.10

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

TARGET_COLUMN = "Machine failure"

MODEL_NAME = "XGBoost Failure Prediction + Isolation Forest Anomaly Detection"