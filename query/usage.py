"""Token usage attributed to the model that actually performed each paid call."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# "generate_retry" is the one stricter regeneration a RETRY grounding policy may make.
Operation = Literal["condense", "generate", "generate_retry"]


@dataclass(frozen=True, slots=True)
class ModelUsage:
    operation: Operation
    model: str
    input_tokens: int
    output_tokens: int
    estimated: bool = False
