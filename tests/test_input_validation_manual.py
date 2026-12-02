from predictive_maintenance.data.input_validation import validate_machine_input


valid_input = {
    "Type": "L",
    "Air temperature [K]": 298.9,
    "Process temperature [K]": 310.2,
    "Rotational speed [rpm]": 2737,
    "Torque [Nm]": 8.8,
    "Tool wear [min]": 142,
}


tests = [
    (
        "Invalid Type",
        {**valid_input, "Type": "X"},
    ),
    (
        "Missing Feature",
        {key: value for key, value in valid_input.items() if key != "Torque [Nm]"},
    ),
    (
        "Non-numeric Value",
        {**valid_input, "Air temperature [K]": "bad"},
    ),
]


for test_name, machine_data in tests:
    try:
        validate_machine_input(machine_data)
        print(f"{test_name}: FAILED — invalid input was accepted.")
    except (ValueError, TypeError) as error:
        print(f"{test_name}: PASSED — {type(error).__name__}: {error}")