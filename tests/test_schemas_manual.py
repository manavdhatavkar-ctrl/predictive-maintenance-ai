from pydantic import ValidationError

from api.schemas import MachineInput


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
        "Invalid Machine Type",
        {**valid_input, "Type": "X"},
    ),
    (
        "Missing Feature",
        {
            key: value
            for key, value in valid_input.items()
            if key != "Torque [Nm]"
        },
    ),
    (
        "Out-of-Range Sensor Value",
        {**valid_input, "Rotational speed [rpm]": 3500},
    ),
    (
        "Unexpected Feature",
        {**valid_input, "UDI": 100},
    ),
]


for test_name, data in tests:
    try:
        MachineInput(**data)
        print(f"{test_name}: FAILED — invalid input accepted.")
    except ValidationError as error:
        print(f"{test_name}: PASSED — input rejected.")
        print(error.errors()[0]["msg"])
