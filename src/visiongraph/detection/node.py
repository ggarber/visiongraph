import time

from ..data import MediaSegment
from ..graph import Node, prepare


class DetectionNode(Node):
    """MediaSegment -> VideoClip, DetectionResult, for every segment. Timing: detect_s.

    It decodes the segment (`await segment.decode(fps, max_count, max_px)`: decoded once per set of
    options and shared with any other node that asks for the same) and publishes the VideoClip
    first, so nodes that count or keep frames can subscribe to it. Then it runs the detector and
    publishes the DetectionResult, with `.clip` set: a VisionNode later in the graph describes those
    frames. A segment that can't be decoded becomes an Error (DecodeError, a ValueError)."""

    def __init__(self, detector, query, fps=2.0, max_count=32, max_px=512):
        self.detector = detector
        self.query = query
        self.opts = {"fps": fps, "max_count": max_count, "max_px": max_px}

    def setup(self):
        self.subscribe(MediaSegment, self.on_segment)

    def prepare(self):
        """The detector downloads and loads its model now (Graph(..., prepare=True))."""
        prepare(self.detector)

    async def on_segment(self, seg):
        clip = await seg.decode(**self.opts)
        await self.publish(clip)
        started = time.monotonic()
        detection = self.detector.detect(clip, self.query)
        seg.timings["detect_s"] = round(time.monotonic() - started, 2)
        detection.segment, detection.clip = seg, clip
        await self.publish(detection)
