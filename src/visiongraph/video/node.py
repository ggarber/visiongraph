import os
import time

from ..data import InputVideoSegment
from ..graph import Node
from . import frames


class DecodeNode(Node):
    """InputVideoSegment -> VideoClip: decodes the segment once into evenly spaced frames.
    A standalone segment file is deleted once decoded. Timings: queued_s, decode_s."""

    def __init__(self, fps=2.0, max_count=32, max_px=512):
        self.opts = {"fps": fps, "max_count": max_count, "max_px": max_px}

    def setup(self):
        self.subscribe(InputVideoSegment, self.on_segment)

    def on_segment(self, seg):
        seg.timings["queued_s"] = round(time.monotonic() - seg.closed_at, 2)
        started = time.monotonic()
        try:
            if seg.cut:
                clip = frames.extract(seg.path, start=seg.start_s, length=seg.length_s, **self.opts)
            else:
                clip = frames.extract(seg.path, known_duration=seg.length_s, **self.opts)
        finally:
            if not seg.cut and os.path.exists(seg.path):
                os.remove(seg.path)
        seg.timings["decode_s"] = round(time.monotonic() - started, 2)
        if seg.end_s is None:
            seg.end_s = round(seg.start_s + clip.duration_s, 3)
        clip.segment = seg
        self.publish(clip)
