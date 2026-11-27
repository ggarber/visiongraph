"""Video input: a camera or a stream cut into segments, and a ring buffer that releases them around
detections. A segment decodes itself into frames: `await segment.decode()`."""

from .camera import CameraSource, camera_input
from .frames import DecodeError, duration, extract, pick
from .ringbuffer import RingBuffer
from .source import StreamSource

__all__ = ["CameraSource", "DecodeError", "RingBuffer", "StreamSource", "camera_input", "duration",
           "extract", "pick"]
