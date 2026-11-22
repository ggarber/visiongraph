"""The graph: depth-first dispatch in node order, and errors that don't stop it."""

import unittest

from visiongraph import Detection, Error, Graph, InputVideoSegment, Node, VisionResult


class Fake(Node):
    """Subscribes to `src`; for each item logs (name, index) and publishes `make(item)`, or raises."""

    def __init__(self, name, log, src, make=None, fail=False):
        self.name, self.log, self.src, self.make, self.fail = name, log, src, make, fail

    def setup(self):
        self.subscribe(self.src, self.on)

    def on(self, item):
        seg = item if isinstance(item, InputVideoSegment) else item.segment
        self.log.append((self.name, seg.index if seg else None))
        if self.fail:
            raise RuntimeError("boom")
        if self.make:
            self.publish(self.make(item))


def detection(seg, detected=True):
    return Detection(detected, 0.9 if detected else 0.1, {"person": 0.9 if detected else 0.1}, ["person"], {},
                     4.0, segment=seg)


class GraphTest(unittest.TestCase):
    def test_depth_first_in_node_order(self):
        log = []
        g = Graph([
            Fake("detect", log, InputVideoSegment, detection),
            Fake("observe", log, Detection),
            Fake("vision", log, Detection, lambda d: VisionResult("text", d.segment, d)),
            Fake("llm", log, VisionResult),
        ])
        for i in range(2):
            g.push(InputVideoSegment(i, "batch", i * 4.0, i * 4.0 + 4))
        g.close(5)
        self.assertEqual(log, [("detect", 0), ("observe", 0), ("vision", 0), ("llm", 0),
                               ("detect", 1), ("observe", 1), ("vision", 1), ("llm", 1)])

    def test_failure_becomes_error_with_segment(self):
        log, errors = [], []
        g = Graph([Fake("detect", log, InputVideoSegment, fail=True), Fake("after", log, InputVideoSegment)])
        g.subscribe(Error, errors.append)
        g.push(InputVideoSegment(3, "realtime", 0.0, 4.0))
        g.close(5)
        self.assertEqual(log, [("detect", 3), ("after", 3)])  # later subscribers still get the item
        self.assertEqual([(e.node, e.segment.index, e.message) for e in errors], [("detect", 3, "RuntimeError: boom")])


if __name__ == "__main__":
    unittest.main()
