"""Object detection: which of a set of labels appear in a clip."""

from .base import Detector, Query
from .laya import LayaDetector
from .node import DetectionNode

__all__ = ["Detector", "DetectionNode", "LayaDetector", "Query"]
