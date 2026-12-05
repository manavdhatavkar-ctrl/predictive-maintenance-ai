from fastapi import FastAPI

from api.schemas import (
    MachineInput,
    FailurePredictionResponse,
    AnomalyResponse,
    AssessmentResponse
)
from predictive_maintenance.models.predict import predict_failure
from predictive_maintenance.models.assessment import assess_machine
from predictive_maintenance.anomaly.predict import predict_anomaly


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