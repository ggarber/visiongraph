"""Object detection: which of a set of labels appear in a clip or a segment."""

from .base import Detector, Query
from .laya import LayaDetector
from .node import DetectionNode
from .objects import ObjectDetectionNode
from .yolo import YoloDetector

__all__ = ["Detector", "DetectionNode", "LayaDetector", "ObjectDetectionNode", "Query", "YoloDetector"]
