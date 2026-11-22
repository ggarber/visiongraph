from dataclasses import dataclass, field


@dataclass
class Query:
    """What to look for. `criteria` = {label: description}, including a "nothing" label; a clip is
    `detected` when P(any of `targets`) >= `threshold`."""
    criteria: dict
    targets: list
    threshold: float = 0.8
    instructions: str = "Which of these can be seen in these video frames?"
    extra: dict = field(default_factory=dict)  # detector-specific options


class Detector:
    """Decides which labels appear in a clip."""

    def detect(self, clip, query):
        """VideoClip, Query -> data.Detection (without segment/clip; the node sets them)."""
        raise NotImplementedError
