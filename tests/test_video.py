"""Video input: time windows, and a fragmented MP4 cut into segments while it arrives (needs ffmpeg)."""

import os
import shutil
import subprocess
import tempfile
import unittest

from visiongraph import Graph, InputVideoSegment, VideoClip
from visiongraph.video import DecodeNode, StreamSource
from visiongraph.video.segmenter import time_windows

HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class TimeWindowsTest(unittest.TestCase):
    def test_batch_then_realtime_and_short_tail_merged(self):
        windows = time_windows(25.5, buffered_s=12.0, lengths={"batch": 10.0, "realtime": 4.0})
        self.assertEqual([(w.mode, w.start_s, w.end_s) for w in windows], [
            ("batch", 0.0, 10.0), ("batch", 10.0, 12.0), ("realtime", 12.0, 16.0), ("realtime", 16.0, 20.0),
            ("realtime", 20.0, 24.0), ("realtime", 24.0, 25.5)])


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class StreamSourceTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "test.mp4")
        # 12 s of test pattern, a keyframe and a fragment every second
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=12",
                        "-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p",
                        "-movflags", "frag_keyframe+empty_moov+default_base_moof", self.path], check=True)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_fmp4_cut_while_arriving_and_decoded(self):
        segments, clips = [], []
        graph = Graph([DecodeNode(fps=1.0)])
        graph.subscribe(InputVideoSegment, segments.append)
        graph.subscribe(VideoClip, clips.append)
        source = StreamSource(graph, buffered_s=8.0, batch_s=4.0, realtime_s=2.0, workdir=self.dir)
        with open(self.path, "rb") as f:
            while True:
                chunk = f.read(4096)
                if not chunk:
                    break
                source.feed(chunk)
        source.close(self.path)
        graph.close(30)
        source.cleanup()
        self.assertTrue(source.fragmented)
        self.assertEqual([(s.mode, s.start_s) for s in segments],
                         [("batch", 0.0), ("batch", 4.0), ("realtime", 8.0), ("realtime", 10.0)])
        self.assertEqual(len(clips), 4)
        self.assertTrue(all(c.frames and c.segment is not None for c in clips))


if __name__ == "__main__":
    unittest.main()
