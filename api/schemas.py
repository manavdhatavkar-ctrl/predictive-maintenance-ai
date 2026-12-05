
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MachineInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Type: Literal["L", "M", "H"] = Field(
        description="Machine quality type: L, M, or H"
    )

    air_temperature: float = Field(
        alias="Air temperature [K]",
        ge=295.0,
        le=305.0,
    )

    process_temperature: float = Field(
        alias="Process temperature [K]",
        ge=305.0,
        le=314.0,
    )

    rotational_speed: float = Field(
        alias="Rotational speed [rpm]",
        ge=1000.0,
        le=3000.0,
    )

    torque: float = Field(
        alias="Torque [Nm]",
        ge=0.0,
        le=80.0,
    )

    tool_wear: float = Field(
        alias="Tool wear [min]",
        ge=0.0,
        le=260.0,
    )
