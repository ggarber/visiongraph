import time

from ..data import MediaSegment
from ..graph import Node, prepare
from .base import Query


class ObjectDetectionNode(Node):
    """MediaSegment -> DetectionResult: is any of `objects` (e.g. ["person", "dog"]) in the segment?

    It decodes a few frames (`await segment.decode(fps, max_count, max_px)`, shared with any node
    that asks for the same options), so it works right after a MediaSource or a RingBuffer on a
    camera, and right after a TransportNode on a server. Timings: decode_s, detect_s.

    `detector` is any Detector: YoloDetector by default (pip install visiongraph), or
    LayaDetector, OpenAIDetector, or your own. A segment is `detected` when P(any object) >= `threshold`.
    Errors (e.g. a file that can't be decoded) become Error items, as with every node."""

    def __init__(self, objects, detector=None, threshold=0.5, fps=1.0, max_px=640, max_count=32, name=None):
        if isinstance(objects, str):
            objects = [o.strip() for o in objects.split(",") if o.strip()]
        if not objects:
            raise ValueError("ObjectDetectionNode needs at least one object to detect")
        if detector is None:
            from .yolo import YoloDetector

            detector = YoloDetector()
        self.objects = list(objects)
        self.detector = detector
        self.query = Query(criteria={o: o for o in self.objects}, targets=self.objects, threshold=threshold)
        self.opts = {"fps": fps, "max_count": max_count, "max_px": max_px}
        if name:
            self.name = name

    def setup(self):
        self.subscribe(MediaSegment, self.on_segment)

    def prepare(self):
        """The detector downloads and loads its model now (Graph(..., prepare=True))."""
        prepare(self.detector)

    async def on_segment(self, seg):
        clip = await seg.decode(**self.opts)
        started = time.monotonic()
        detection = self.detector.detect(clip, self.query)
        seg.timings["detect_s"] = round(time.monotonic() - started, 2)
        detection.segment, detection.clip = seg, clip
        await self.publish(detection)
