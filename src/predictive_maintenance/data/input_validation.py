from predictive_maintenance.features.preprocessing import FEATURE_COLUMNS


EXPECTED_CATEGORICAL_VALUES = {
    "Type": {"L", "M", "H"}
}

NUMERIC_RANGES = {
    "Air temperature [K]": (295.0, 305.0),
    "Process temperature [K]": (305.0, 314.0),
    "Rotational speed [rpm]": (1000.0, 3000.0),
    "Torque [Nm]": (0.0, 80.0),
    "Tool wear [min]": (0.0, 260.0),
}

def validate_machine_input(machine_data: dict) -> None:
    if not isinstance(machine_data, dict):
        raise TypeError("Machine input must be a dictionary.")

    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in machine_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    unexpected_features = [
        feature
        for feature in machine_data
        if feature not in FEATURE_COLUMNS
    ]

    if unexpected_features:
        raise ValueError(
            f"Unexpected features: {unexpected_features}"
        )

    for feature, allowed_values in EXPECTED_CATEGORICAL_VALUES.items():
        if machine_data[feature] not in allowed_values:
            raise ValueError(
                f"Invalid value for '{feature}'. "
                f"Expected one of: {sorted(allowed_values)}"
            )

    for feature in FEATURE_COLUMNS:
        if machine_data[feature] is None:
            raise ValueError(
                f"Feature '{feature}' cannot be None."
            )

    for feature in FEATURE_COLUMNS[1:]:
        if not isinstance(machine_data[feature], (int, float)):
            raise TypeError(
                f"Feature '{feature}' must be numeric."
            )

    for feature, (minimum, maximum) in NUMERIC_RANGES.items():
        value = machine_data[feature]

        if not minimum <= value <= maximum:
            raise ValueError(
                f"Feature '{feature}' is outside the expected range "
                f"[{minimum}, {maximum}]. Received: {value}"
            )