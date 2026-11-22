"""A graph with a detector of your own: no GPU, no model download.

Finds the segments of a video where the picture is mostly bright, and prints one context line
per segment. Swap `BrightnessDetector` for `LayaDetector` (pip install "visiongraph[laya]") to
ask a real model which labels it sees.

    python examples/print_detections.py video.mp4
"""

import sys

from PIL import ImageStat

from visiongraph import ContextUpdate, Detection, Graph, Node
from visiongraph.detection import DetectionNode, Detector, Query
from visiongraph.llm import Context
from visiongraph.video import DecodeNode, StreamSource


class BrightnessDetector(Detector):
    """P(bright) = mean luminance of the frames, 0-1."""

    def detect(self, clip, query):
        p = sum(ImageStat.Stat(f.convert("L")).mean[0] for f in clip.frames) / len(clip.frames) / 255
        probs = {"bright": round(p, 4), "nothing": round(1 - p, 4)}
        return Detection(detected=p >= query.threshold, probability=round(p, 4), label_probabilities=probs,
                         targets=list(query.targets), answers={}, duration_s=clip.duration_s)


class Timeline(Node):
    """A node of your own: one context line per detection."""

    def __init__(self):
        self.context = Context()

    def setup(self):
        self.subscribe(Detection, self.on_detection)

    def on_detection(self, d):
        self.publish(ContextUpdate(self.context.add(d.segment, d.short()), d.segment))


def main(path):
    timeline = Timeline()
    graph = Graph([
        DecodeNode(fps=1.0),
        DetectionNode(BrightnessDetector(), Query(criteria={}, targets=["bright"], threshold=0.5)),
        timeline,
    ])
    graph.subscribe(ContextUpdate, lambda u: print(u.line))
    source = StreamSource(graph, batch_s=5.0)
    with open(path, "rb") as f:
        while True:
            chunk = f.read(64 * 1024)  # as if it were arriving over the network
            if not chunk:
                break
            source.feed(chunk)
    source.close(path)  # a regular (not fragmented) mp4 is cut by time here
    graph.close()
    source.cleanup()


if __name__ == "__main__":
    main(sys.argv[1])
