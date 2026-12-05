import requests


API_BASE_URL = "http://127.0.0.1:8000"


def assess_machine(machine_data: dict) -> dict:
    endpoint = f"{API_BASE_URL}/assess"

    try:
        response = requests.post(
            endpoint,
            json=machine_data,
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.Timeout:
        raise RuntimeError(
            "The API request timed out. Please try again."
        )

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Cannot connect to the FastAPI server. "
            "Please ensure the API is running."
        )

    except requests.exceptions.HTTPError as error:
        raise RuntimeError(
            f"API returned an error: {error.response.text}"
        )


def get_model_info() -> dict:
    endpoint = f"{API_BASE_URL}/model-info"

    try:
        response = requests.get(
            endpoint,
            timeout=10,
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.Timeout:
        raise RuntimeError("Model information request timed out.")

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Cannot connect to the FastAPI server."
        )

    except requests.exceptions.HTTPError as error:
        raise RuntimeError(
            f"API returned an error: {error.response.text}"
        )


def get_failure_explanation(machine_data: dict) -> dict:
    endpoint = f"{API_BASE_URL}/explain"

    try:
        response = requests.post(
            endpoint,
            json=machine_data,
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.Timeout:
        raise RuntimeError(
            "SHAP explanation request timed out."
        )

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Cannot connect to the FastAPI server."
        )

    except requests.exceptions.HTTPError as error:
        raise RuntimeError(
            f"API returned an error: {error.response.text}"
        )
