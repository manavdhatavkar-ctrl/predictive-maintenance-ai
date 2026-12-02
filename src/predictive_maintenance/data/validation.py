import pandas as pd

from predictive_maintenance.features.preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


def validate_dataset(df: pd.DataFrame) -> None:
    """
    Validate the minimum structure required by the predictive
    maintenance model.

    Raises
    ------
    TypeError
        If the input is not a pandas DataFrame.

    ValueError
        If required columns are missing or the dataset contains
        missing values in model features or target.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    required_data = df[REQUIRED_COLUMNS]

    if required_data.isnull().any().any():
        raise ValueError(
            "Dataset contains missing values in required columns."
        )