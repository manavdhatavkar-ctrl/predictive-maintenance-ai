from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

from predictive_maintenance.features.preprocessing import build_preprocessor


def build_failure_model():
    """
    Build the XGBoost failure prediction pipeline.
    """

    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss"
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model)
        ]
    )

    return pipeline