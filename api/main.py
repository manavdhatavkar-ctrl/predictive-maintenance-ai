from fastapi import FastAPI

from api.schemas import (
    MachineInput,
    FailurePredictionResponse,
    AnomalyResponse,
    AssessmentResponse,
    ModelInfoResponse,
    ExplanationResponse
)
from predictive_maintenance.models.predict import predict_failure
from predictive_maintenance.models.assessment import assess_machine
from predictive_maintenance.anomaly.predict import predict_anomaly
from predictive_maintenance.models.metadata import (
    MODEL_NAME,
    MODEL_VERSION,
    FAILURE_THRESHOLD,
    ANOMALY_CONTAMINATION,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from predictive_maintenance.data.input_validation import (
    validate_machine_input,
)
from predictive_maintenance.explainability.explainer import (
    explain_failure_prediction,
)


app = FastAPI(
    title="Predictive Maintenance AI",
    description=(
        "Machine failure prediction and anomaly detection "
        "using Machine Learning."
    ),
    version="1.0.0",
)


@app.get("/")
def root():
    return {
        "message": "Predictive Maintenance AI API is running.",
        "version": "1.0.0",
        "status": "online",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Predictive Maintenance AI API",
    }


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
)
def model_info():
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "failure_threshold": FAILURE_THRESHOLD,
        "anomaly_contamination": ANOMALY_CONTAMINATION,
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
    }


@app.post(
    "/predict",
    response_model=FailurePredictionResponse,
)
def predict(machine: MachineInput):
    machine_data = machine.model_dump(by_alias=True)

    result = predict_failure(machine_data)

    return result


@app.post(
    "/anomaly",
    response_model=AnomalyResponse,
)
def detect_anomaly(machine: MachineInput):
    machine_data = machine.model_dump(by_alias=True)

    result = predict_anomaly(machine_data)

    return result


@app.post(
    "/assess",
    response_model=AssessmentResponse,
)
def assess(machine: MachineInput):
    machine_data = machine.model_dump(by_alias=True)

    result = assess_machine(machine_data)

    return result


@app.post(
    "/explain",
    response_model=ExplanationResponse,
    tags=["Explainability"],
)
def explain_machine(machine: MachineInput):
    machine_data = machine.model_dump(by_alias=True)

    validate_machine_input(machine_data)

    explanation = explain_failure_prediction(machine_data)

    return explanation
