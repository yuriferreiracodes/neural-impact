"""Messages that the browser can send."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter

from app.ai_model import AppModelName
from app.scenarios import ScenarioId


class RunMessage(BaseModel):
    type: Literal["run"]
    model: AppModelName
    scenario: ScenarioId
    force: float = Field(ge=0, le=1)


class ResetMessage(BaseModel):
    """Play the scenario again from zero, if it has already started."""

    type: Literal["reset"]
    force: float = Field(ge=0, le=1)


class SlowMotionMessage(BaseModel):
    type: Literal["slow_motion"]
    enabled: bool


ClientMessage = Annotated[
    RunMessage | ResetMessage | SlowMotionMessage, Field(discriminator="type")
]
client_message_adapter: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)
