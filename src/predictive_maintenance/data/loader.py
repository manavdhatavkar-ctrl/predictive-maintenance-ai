from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ai4i2020.csv"
)


def load_dataset(data_path=None):
    """
    Load the predictive maintenance dataset.

    Parameters
    ----------
    data_path : str or Path, optional
        Path to the CSV file. If omitted, the project's
        default raw dataset path is used.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset.
    """

    path = Path(data_path) if data_path else DEFAULT_DATA_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    return pd.read_csv(path)