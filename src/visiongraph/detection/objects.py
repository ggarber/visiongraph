import time

from ..data import InputVideoSegment
from ..graph import Node
from ..video import frames
from .base import Query


class ObjectDetectionNode(Node):
    """InputVideoSegment -> Detection: is any of `objects` (e.g. ["person", "dog"]) in the segment?

    It decodes a few frames itself (`fps`, `max_px`) and leaves the segment's file in place, so
    it works right after a CameraSource or a RingBuffer on a camera, and right after a
    TransportNode on a server. Put it before a DecodeNode, which deletes the file once decoded.

    `detector` is any Detector: YoloDetector by default (pip install "visiongraph[yolo]"), or
    LayaDetector, or your own. A segment is `detected` when P(any object) >= `threshold`.
    Errors (e.g. a file that can't be decoded) become Error items, as with every node."""

    def __init__(self, objects, detector=None, threshold=0.5, fps=1.0, max_px=640, name=None):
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
        self.opts = {"fps": fps, "max_px": max_px}
        if name:
            self.name = name

    def setup(self):
        self.subscribe(InputVideoSegment, self.on_segment)

    def on_segment(self, seg):
        started = time.monotonic()
        if seg.cut:
            clip = frames.extract(seg.path, start=seg.start_s, length=seg.length_s, **self.opts)
        else:
            clip = frames.extract(seg.path, known_duration=seg.length_s, **self.opts)
        clip.segment = seg
        detection = self.detector.detect(clip, self.query)
        seg.timings["detect_s"] = round(time.monotonic() - started, 2)
        detection.segment, detection.clip = seg, clip
        self.publish(detection)
