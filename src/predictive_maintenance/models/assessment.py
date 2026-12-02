from predictive_maintenance.anomaly.predict import predict_anomaly
from predictive_maintenance.models.predict import predict_failure


def assess_machine(machine_data: dict) -> dict:
    failure_result = predict_failure(machine_data)
    anomaly_result = predict_anomaly(machine_data)

    return {
        "failure": failure_result,
        "anomaly": anomaly_result,
    }