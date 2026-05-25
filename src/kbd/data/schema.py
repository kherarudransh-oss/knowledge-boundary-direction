from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Example:
    id: str
    domain: str
    label: str
    subtype: str
    question: str
    answer: Optional[str] = None
    source: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
