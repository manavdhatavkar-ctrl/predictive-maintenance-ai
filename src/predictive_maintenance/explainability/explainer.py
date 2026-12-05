import pandas as pd
import shap

from predictive_maintenance.features.preprocessing import (
    FEATURE_COLUMNS,
)
from predictive_maintenance.models.load import load_failure_model


def explain_failure_prediction(machine_data: dict) -> dict:
    pipeline = load_failure_model()

    preprocessor = pipeline.named_steps["preprocessor"]
    xgb_model = pipeline.named_steps["model"]

    input_data = pd.DataFrame([machine_data])
    input_data = input_data[FEATURE_COLUMNS]

    transformed_data = preprocessor.transform(input_data)

    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(xgb_model)

    shap_values = explainer.shap_values(transformed_data)

    contributions = shap_values[0]

    feature_contributions = {
        str(feature_name): float(contribution)
        for feature_name, contribution
        in zip(feature_names, contributions)
    }

    sorted_contributions = dict(
        sorted(
            feature_contributions.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
    )

    return {
        "base_value": float(explainer.expected_value),
        "feature_contributions": sorted_contributions,
    }
