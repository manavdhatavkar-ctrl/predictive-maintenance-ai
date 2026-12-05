
from fastapi import FastAPI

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
