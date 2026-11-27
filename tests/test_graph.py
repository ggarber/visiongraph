"""The graph: depth-first dispatch in node order, sync and async handlers, and errors that don't stop it."""

import asyncio
import threading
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

    def test_async_handlers_awaited_in_order(self):
        log = []

        async def slow(seg):
            await asyncio.sleep(0.02)
            log.append(("slow", seg.index))

        g = Graph([])
        g.subscribe(InputVideoSegment, slow)
        g.subscribe(InputVideoSegment, lambda s: log.append(("sync", s.index)))
        for i in range(3):
            g.push(InputVideoSegment(i, "batch", 0.0, 4.0))
        g.close(5)
        # each async handler finishes before the next subscriber, and items never overlap
        self.assertEqual(log, [("slow", 0), ("sync", 0), ("slow", 1), ("sync", 1), ("slow", 2), ("sync", 2)])

    def test_awaited_publish_dispatches_right_away(self):
        log = []

        class Async(Node):
            def setup(self):
                self.subscribe(InputVideoSegment, self.on)

            async def on(self, seg):
                log.append("before")
                await self.publish(detection(seg))
                log.append("after")
                await self.publish(VisionResult("x", seg))
                log.append("end")

        g = Graph([Async()])
        g.subscribe(Detection, lambda d: log.append("detection"))
        g.subscribe(VisionResult, lambda v: log.append("vision"))
        g.subscribe(InputVideoSegment, lambda s: log.append("next subscriber"))
        g.push(InputVideoSegment(0, "batch", 0.0, 4.0))
        g.close(5)
        self.assertEqual(log, ["before", "detection", "after", "vision", "end", "next subscriber"])

    def test_unawaited_publish_runs_after_the_handler_before_the_next_subscriber(self):
        log = []

        class Sync(Node):
            def setup(self):
                self.subscribe(InputVideoSegment, self.on)

            def on(self, seg):
                self.publish(detection(seg))
                self.publish(VisionResult("x", seg))
                log.append("handler done")

        class Mixed(Node):
            def setup(self):
                self.subscribe(InputVideoSegment, self.on)

            async def on(self, seg):
                self.publish(Detection(False, 0.1, {}, [], {}, 1.0, segment=seg))   # not awaited
                await self.publish(VisionResult("awaited", seg))                    # flushes the one above first
                log.append("mixed done")

        g = Graph([Sync(), Mixed()])
        g.subscribe(Detection, lambda d: log.append("detection %s" % d.detected))
        g.subscribe(VisionResult, lambda v: log.append("vision %s" % v.text))
        g.subscribe(InputVideoSegment, lambda s: log.append("last subscriber"))
        g.push(InputVideoSegment(0, "batch", 0.0, 4.0))
        g.close(5)
        self.assertEqual(log, ["handler done", "detection True", "vision x",
                               "detection False", "vision awaited", "mixed done", "last subscriber"])

    def test_async_failure_becomes_error_after_what_it_published(self):
        log, errors = [], []

        class Failing(Node):
            def setup(self):
                self.subscribe(InputVideoSegment, self.on)

            async def on(self, seg):
                await asyncio.sleep(0)
                self.publish(detection(seg))
                raise ValueError("bad video")

        g = Graph([Failing()])
        g.subscribe(Detection, lambda d: log.append("detection"))
        g.subscribe(Error, lambda e: log.append("error"))
        g.subscribe(Error, errors.append)
        g.subscribe(InputVideoSegment, lambda s: log.append("after"))
        g.push(InputVideoSegment(5, "batch", 0.0, 4.0))
        g.close(5)
        self.assertEqual(log, ["detection", "error", "after"])
        self.assertEqual([(e.node, e.segment.index, e.message) for e in errors], [("Failing", 5, "ValueError: bad video")])

    def test_publish_from_another_thread_is_queued(self):
        log = []
        g = Graph([])
        g.subscribe(InputVideoSegment, lambda s: log.append((s.index, threading.current_thread() is g._thread)))
        t = threading.Thread(target=lambda: g.publish(InputVideoSegment(7, "batch", 0.0, 1.0)))
        t.start()
        t.join()
        g.close(5)
        self.assertEqual(log, [(7, True)])

    def test_cancel_drops_queued_items(self):
        log, started = [], threading.Event()
        release = threading.Event()

        async def slow(seg):
            started.set()
            await asyncio.to_thread(release.wait, 5)
            log.append(seg.index)

        g = Graph([])
        g.subscribe(InputVideoSegment, slow)
        for i in range(3):
            g.push(InputVideoSegment(i, "batch", 0.0, 1.0))
        started.wait(5)
        g.cancel()
        release.set()
        g._thread.join(5)
        self.assertEqual(log, [0])
        self.assertFalse(g._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
