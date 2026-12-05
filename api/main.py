from fastapi import FastAPI

from api.schemas import (
    MachineInput,
    FailurePredictionResponse,
)
from predictive_maintenance.models.predict import predict_failure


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


@app.post(
    "/predict",
    response_model=FailurePredictionResponse,
)
def predict(machine: MachineInput):
    machine_data = machine.model_dump(by_alias=True)

    result = predict_failure(machine_data)

    return result
