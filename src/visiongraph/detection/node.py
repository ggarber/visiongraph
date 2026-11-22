import time

from ..data import VideoClip
from ..graph import Node


class DetectionNode(Node):
    """VideoClip -> Detection, for every clip. Timing: detect_s."""

    def __init__(self, detector, query):
        self.detector = detector
        self.query = query

    def setup(self):
        self.subscribe(VideoClip, self.on_clip)

    def on_clip(self, clip):
        started = time.monotonic()
        detection = self.detector.detect(clip, self.query)
        if clip.segment is not None:
            clip.segment.timings["detect_s"] = round(time.monotonic() - started, 2)
        detection.segment, detection.clip = clip.segment, clip
        self.publish(detection)
