import pandas as pd

from predictive_maintenance.data.input_validation import validate_machine_input
from predictive_maintenance.features.preprocessing import FEATURE_COLUMNS
from predictive_maintenance.models.load import load_failure_model
from predictive_maintenance.models.metadata import FAILURE_THRESHOLD



def predict_failure(machine_data: dict) -> dict:
    validate_machine_input(machine_data)

    model = load_failure_model()

    input_data = pd.DataFrame([machine_data])
    input_data = input_data[FEATURE_COLUMNS]

    failure_probability = model.predict_proba(input_data)[0, 1]
    prediction = int(failure_probability >= FAILURE_THRESHOLD)

    if failure_probability >= 0.70:
        risk = "High"
    elif failure_probability >= FAILURE_THRESHOLD:
        risk = "Medium"
    else:
        risk = "Low"

    return {
        "failure_probability": float(failure_probability),
        "prediction": prediction,
        "risk": risk,
    }