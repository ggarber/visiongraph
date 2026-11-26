"""Context: one line per segment, and compaction into a running summary."""

import unittest

from visiongraph import InputVideoSegment
from visiongraph.llm import Context


def seg(i, length=10.0):
    return InputVideoSegment(i, "batch", i * length, (i + 1) * length)


class ContextTest(unittest.TestCase):
    def test_line_is_replaced_and_kept_on_one_line(self):
        c = Context()
        c.add(seg(0), "nothing detected")
        c.add(seg(0), "person (p=0.90):\n  A man\nwaves.")
        self.assertEqual(c.lines(), ["[00:00-00:10 batch] person (p=0.90): A man waves."])

    def test_compaction_keeps_the_newest_lines(self):
        calls = []

        def summarize(previous, lines):
            calls.append((previous, lines))
            return "summary %d" % len(calls)

        c = Context(summarize, compact_at=4, keep_recent=2)
        for i in range(6):
            c.add(seg(i), "line %d" % i)
        # 4 lines -> the oldest 2 folded; 4 again at i=5 -> 2 more folded together with the summary
        self.assertEqual([len(lines) for _, lines in calls], [2, 2])
        self.assertEqual(calls[1][0], "summary 1")
        self.assertEqual(c.lines(), ["[00:00-00:40 summary] summary 2",
                                     "[00:40-00:50 batch] line 4", "[00:50-01:00 batch] line 5"])

    def test_history_keeps_compacted_lines_and_marks_compactions(self):
        c = Context(lambda previous, lines: "summary", compact_at=3, keep_recent=1)
        c.add(seg(0), "first")
        c.add(seg(0), "first, described")  # replaced: only the latest version is kept
        for i in range(1, 4):
            c.add(seg(i), "line %d" % i)
        h = c.history()
        self.assertEqual([e["type"] for e in h], ["line", "line", "line", "compaction", "line"])
        self.assertEqual(h[0]["text"], "[00:00-00:10 batch] first, described")
        self.assertEqual((h[3]["windows"], h[3]["summary"], h[3]["start_s"], h[3]["end_s"]), ([0, 1], "summary", 0.0, 20.0))
        self.assertEqual(h[4], {"type": "line", "window": 3, "start_s": 30.0, "end_s": 40.0,
                                "text": "[00:30-00:40 batch] line 3"})
        self.assertEqual(len(c.lines()), 3)  # the context itself is compacted
        h[0]["text"] = "changed"
        self.assertEqual(c.history()[0]["text"], "[00:00-00:10 batch] first, described")  # copies

    def test_failed_compaction_loses_nothing(self):
        def summarize(previous, lines):
            raise RuntimeError("model down")

        c = Context(summarize, compact_at=2, keep_recent=1)
        for i in range(3):
            c.add(seg(i), "line %d" % i)
        self.assertEqual(len(c.lines()), 3)
        self.assertEqual(c.compactions[0]["error"], "RuntimeError: model down")
        failed = [e for e in c.history() if e["type"] == "compaction"]
        self.assertEqual((failed[0]["summary"], failed[0]["error"]), (None, "RuntimeError: model down"))


if __name__ == "__main__":
    unittest.main()
