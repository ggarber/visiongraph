"""TransportNode and its codec: two graphs, as on two machines. In-memory pair always; a real
WebSocket on localhost when `websockets` is installed (pip install "visiongraph[ws]")."""

import os
import socket
import tempfile
import unittest

from PIL import Image

from visiongraph import (ContextUpdate, Detection, EndOfStream, Graph, InputVideoSegment, Node, Response, ToolResponse,
                         VideoClip, VisionResult)
from visiongraph.llm import LLMNode
from visiongraph.transport import TransportNode, memory_pair
from visiongraph.transport import codec

try:
    import websockets  # noqa: F401
    HAVE_WS = True
except ImportError:
    HAVE_WS = False


def seg(i):
    return InputVideoSegment(i, "batch", i * 4.0, i * 4.0 + 4)


def detection(s, label="person", p=0.9):
    return Detection(p >= 0.5, p, {label: p, "nothing": 1 - p}, [label], {}, 4.0, segment=s)


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def chat(self, messages, **kw):
        self.prompts.append(messages[-1]["content"])
        return "Planned.", [], {"s": 0.0}


def roundtrip(obj):
    ctx = codec.DecodeContext()
    try:
        return codec.decode(codec.encode(obj), ctx), ctx
    except Exception:
        ctx.cleanup()
        raise


class CodecTest(unittest.TestCase):
    def test_results_round_trip(self):
        d, ctx = roundtrip(detection(seg(3)))
        self.assertEqual((d.segment.index, d.segment.start_s, d.short()), (3, 12.0, "person (p=0.90)"))
        v, _ = roundtrip(VisionResult("A man waves.", seg(1), detection(seg(1))))
        self.assertEqual((v.text, v.detection.short(), v.segment.index), ("A man waves.", "person (p=0.90)", 1))
        r, _ = roundtrip(ToolResponse("c1", "send_alert", {"message": "hi"}, {"delivered": True}))
        self.assertEqual((r.name, r.result), ("send_alert", {"delivered": True}))
        self.assertIsInstance(roundtrip(EndOfStream())[0], EndOfStream)
        ctx.cleanup()

    def test_media_travels(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"\x00\x00\x00\x18ftypmp42" + os.urandom(1000))
        s = InputVideoSegment(0, "realtime", 0.0, 4.0, path=f.name)
        got, ctx = roundtrip(s)
        with open(got.path, "rb") as a, open(f.name, "rb") as b:
            self.assertEqual(a.read(), b.read())
        os.remove(f.name)
        ctx.cleanup()
        clip, ctx = roundtrip(VideoClip([Image.new("RGB", (64, 48), (200, 30, 30))], [0.0], 1.0, 1.0, seg(2)))
        self.assertEqual((clip.frames[0].size, clip.segment.index), ((64, 48), 2))
        r, g, b = clip.frames[0].getpixel((10, 10))
        self.assertTrue(r > 150 and g < 80)   # JPEG keeps the colour
        ctx.cleanup()


class Detector(Node):
    """Client side: turns segments into detections (stands in for a real detector)."""

    def setup(self):
        self.subscribe(InputVideoSegment, lambda s: self.publish(detection(s)))


def run_distributed(client_transport, server_transport):
    """Client: segments -> detections -> sent. Server: detections -> LLMNode -> Response -> sent back."""
    llm = FakeLLM()
    server_node = TransportNode(server_transport, server=True, send=[Response, ContextUpdate])
    llm_node = LLMNode(llm, "system", "Timeline:\n{context}")
    server = Graph([server_node, llm_node], name="server")
    client_node = TransportNode(client_transport, send=[Detection, EndOfStream])
    client = Graph([Detector(), client_node], name="client")
    for i in range(3):
        client.push(seg(i))
    client.close(10)                      # its EndOfStream goes to the server
    assert server_node.ended.wait(10), "the server never got EndOfStream"
    server.close(10)                      # the LLMNode answers; the Response goes back
    response = client_node.wait(Response, timeout=10)
    lines = [u.line for u in client_node._received if isinstance(u, ContextUpdate)]
    client_node.close()
    server_node.close()
    return llm, response, lines


class TransportTest(unittest.TestCase):
    def test_detections_to_server_response_back(self):
        a, b = memory_pair()
        llm, response, lines = run_distributed(a, b)
        self.assertEqual(response.text, "Planned.")
        self.assertIn('<detection start="00:04" end="00:08" mode="batch">person (p=0.90)</detection>',
                      llm.prompts[0])                                             # the client's detections, in context
        self.assertEqual(len(lines), 3)                                         # and the server's lines came back

    def test_received_items_are_not_echoed(self):
        a, b = memory_pair()
        got_back = []
        node_a = TransportNode(a, send=[Detection])
        g_a = Graph([node_a])
        node_b = TransportNode(b, server=True, send=[Detection])   # forwards the same type
        g_b = Graph([node_b])
        g_b.subscribe(Detection, lambda d: got_back.append("b"))
        g_a.subscribe(Detection, lambda d: got_back.append("a"))
        g_a.publish(detection(seg(0)))
        node_b.wait(Detection, timeout=5)
        g_a.close(5), g_b.close(5)
        self.assertEqual(sorted(got_back), ["a", "b"])   # b got it once and didn't send it back to a

    @unittest.skipUnless(HAVE_WS, "needs websockets (pip install visiongraph[ws])")
    def test_over_a_real_websocket(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        url = "ws://127.0.0.1:%d" % port
        llm, response, lines = run_distributed(url, url)
        self.assertEqual(response.text, "Planned.")
        self.assertIn("person (p=0.90)", llm.prompts[0])


class TraceTest(unittest.TestCase):
    def test_trace_logs_events_and_handlers(self):
        with self.assertLogs("visiongraph.trace", level="INFO") as logs:
            g = Graph([Detector()], name="g", trace=True)
            g.push(seg(5))
            g.close(5)
        text = "\n".join(logs.output)
        self.assertIn("push InputVideoSegment #5 (from outside)", text)
        self.assertIn("publish InputVideoSegment #5 (by queue)", text)
        self.assertIn("Detector handled InputVideoSegment", text)
        self.assertIn("publish Detection #5 person (p=0.90) (by Detector)", text)

    def test_env_var_turns_it_on(self):
        os.environ["TRACE"] = "1"
        try:
            self.assertTrue(Graph([], name="t").trace)
        finally:
            del os.environ["TRACE"]
        self.assertFalse(Graph([], name="t2").trace)


if __name__ == "__main__":
    unittest.main()
