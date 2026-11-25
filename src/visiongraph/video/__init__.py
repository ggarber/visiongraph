"""Video input: a camera or a stream cut into segments, a ring buffer that releases them around
detections, and segments decoded into frames."""

from .camera import CameraSource, camera_input
from .frames import DecodeError, duration, extract, pick
from .node import DecodeNode
from .ringbuffer import RingBuffer
from .source import StreamSource

__all__ = ["CameraSource", "DecodeError", "DecodeNode", "RingBuffer", "StreamSource", "camera_input", "duration",
           "extract", "pick"]
