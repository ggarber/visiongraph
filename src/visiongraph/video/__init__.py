"""Video input: fMP4 streams cut into segments, and segments decoded into frames."""

from .frames import DecodeError, duration, extract, pick
from .node import DecodeNode
from .source import StreamSource

__all__ = ["DecodeError", "DecodeNode", "StreamSource", "duration", "extract", "pick"]
