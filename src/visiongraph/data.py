"""The data objects nodes pass to each other. Plain dataclasses: apps can define their own types
and publish them the same way."""

import math
from dataclasses import dataclass, field
from typing import Any, Optional

BATCH, REALTIME = "batch", "realtime"


def fmt_time(s):
    """Seconds as mm:ss."""
    s = max(0, int(math.floor(s + 0.5)))
    return "%02d:%02d" % (s // 60, s % 60)


@dataclass(eq=False)
class InputVideoSegment:
    """A piece of the input video, analysed on its own.

    `path` is a standalone video file of just this segment (`cut=False`), or the whole video,
    from which `start_s`..`end_s` is cut when it's decoded (`cut=True`). `mode` is BATCH for
    recorded video and REALTIME for live video. `timings` collects each node's step times."""
    index: int
    mode: str
    start_s: float
    end_s: Optional[float] = None       # None until known (the last segment of a stream)
    path: str = ""
    cut: bool = False
    fragments: int = 0
    closed_at: float = 0.0              # time.monotonic() when the segment was complete
    timings: dict = field(default_factory=dict)

    @property
    def length_s(self):
        return None if self.end_s is None else self.end_s - self.start_s


@dataclass(eq=False)
class ReleasedSegment:
    """A segment a RingBuffer let through: the ones it had stored when something was detected
    (`segment.mode` BATCH), then the live ones (REALTIME) until nothing is detected for a while.
    It's its own type so a TransportNode can send just these and not every captured segment;
    the peer receives a plain InputVideoSegment."""
    segment: InputVideoSegment


@dataclass(eq=False)
class VideoClip:
    """A segment decoded into evenly spaced frames."""
    frames: list                        # PIL RGB images
    times: list                         # seconds from the start of the clip, one per frame
    duration_s: float
    fps: float                          # rate the frames were sampled at
    segment: Optional[InputVideoSegment] = None


@dataclass(eq=False)
class Detection:
    """What a detector found in a clip. `label_probabilities` has P(label) for every label it was
    asked about; `targets` are the labels that count; `detected` is P(any target) >= threshold."""
    detected: bool
    probability: float
    label_probabilities: dict
    targets: list
    answers: dict                       # the detector's raw output
    duration_s: float
    frame_times_s: list = field(default_factory=list)
    segment: Optional[InputVideoSegment] = None
    clip: Optional[VideoClip] = None

    def to_dict(self):
        return {"detected": self.detected, "probability": self.probability,
                "label_probabilities": self.label_probabilities, "targets": self.targets,
                "answers": self.answers, "duration_s": self.duration_s, "frame_times_s": self.frame_times_s}

    def _top(self):
        return sorted(((p, l) for l, p in self.label_probabilities.items() if l in self.targets), reverse=True)

    def objects(self, min_p=0.05):
        """Target labels with P >= min_p, most likely first, as {label, confidence, box, tags}.
        box and tags are None and [] for detectors that don't localize."""
        return [{"label": l, "confidence": round(p, 4), "box": None, "tags": []}
                for p, l in self._top() if p >= min_p]

    def short(self):
        """'person (p=0.93), box (p=0.10)' or 'nothing detected (p=0.08)'."""
        if not self.detected:
            return "nothing detected (p=%.2f)" % self.probability
        top = self._top()
        return ", ".join("%s (p=%.2f)" % (l, p) for p, l in top if p >= 0.05) or top[0][1]

    def summary(self):
        if not self.detected:
            return "None of %s detected (p=%.2f)." % (", ".join(self.targets), self.probability)
        return "Detected in a %.1fs clip: %s." % (self.duration_s, self.short())


@dataclass(eq=False)
class VisionResult:
    """A vision model's description of a segment."""
    text: str
    segment: Optional[InputVideoSegment] = None
    detection: Optional[Detection] = None


@dataclass(eq=False)
class ContextUpdate:
    """The LLM node's context line for a segment (published again when the line changes)."""
    line: str
    segment: Optional[InputVideoSegment] = None


@dataclass(eq=False)
class ToolRequest:
    call_id: str
    name: str
    arguments: dict


@dataclass(eq=False)
class ToolResponse:
    call_id: str
    name: str
    arguments: dict
    result: Any


@dataclass(eq=False)
class Response:
    """The LLM node's answer once the stream ended: its final text and the tools it called."""
    text: str
    tool_calls: list                    # [{name, arguments, result}]
    stats: dict = field(default_factory=dict)   # llm_s, tokens (per turn), tools_s


@dataclass(eq=False)
class EndOfStream:
    """No more input. Pushed by Graph.close()."""


@dataclass(eq=False)
class Error:
    """A node's handler raised. `data` is what it was handling, `segment` the segment it was
    about (None for errors not tied to one, such as the LLM node's answer)."""
    node: str
    data: Any
    exception: BaseException
    segment: Optional[InputVideoSegment] = None

    @property
    def message(self):
        return "%s: %s" % (type(self.exception).__name__, self.exception)
