"""One agent split across two machines: the client (e.g. a camera) decodes the video and detects
objects, the server plans with the detections added to its context. A TransportNode on each side
forwards the data over a WebSocket (pip install "visiongraph[ws]").

    python examples/distributed.py server                          # listens on ws://0.0.0.0:8765
    python examples/distributed.py client video.mp4 --url ws://SERVER:8765

Detection: --detector laya uses Laya (pip install "visiongraph[laya]"); the default "motion" needs no
model (it reports "movement" when frames change). Planning: --llm qwen uses Qwen3.5 (pip install
"visiongraph[qwen]"); the default "rules" needs no model (it alerts when a segment had something).
Set TRACE=1 to see every item each side publishes and every node that handles it.
"""

import argparse
import logging

from PIL import ImageChops, ImageStat

from visiongraph import ContextUpdate, Detection, EndOfStream, Graph, Response, ToolResponse
from visiongraph.detection import DetectionNode, Detector, Query
from visiongraph.llm import LLMNode, Tool
from visiongraph.transport import TransportNode
from visiongraph.video import DecodeNode, StreamSource


class MotionDetector(Detector):
    """P(movement) from how much consecutive frames differ: no model needed."""

    def detect(self, clip, query):
        diffs = [ImageStat.Stat(ImageChops.difference(a.convert("L"), b.convert("L"))).mean[0] / 255
                 for a, b in zip(clip.frames, clip.frames[1:])]
        p = min(1.0, 10 * max(diffs, default=0.0))
        return Detection(detected=p >= query.threshold, probability=round(p, 4),
                         label_probabilities={"movement": round(p, 4), "nothing": round(1 - p, 4)},
                         targets=list(query.targets), answers={}, duration_s=clip.duration_s)


class RulesLLM:
    """Stands in for an LLM: alerts once if any context line has a detection, else answers."""

    def chat(self, messages, tools=None, **kw):
        if messages[-1]["role"] == "tool":
            return "Alerted the owner.", [], {"s": 0.0}
        lines = [l for l in messages[-1]["content"].splitlines() if l.startswith("[") and "nothing detected" not in l]
        if lines:
            return "", [{"id": "c1", "name": "send_alert", "arguments": {"message": "Seen: " + lines[0]}}], {"s": 0.0}
        return "Nothing happened.", [], {"s": 0.0}


def run_client(args):
    if args.detector == "laya":
        from visiongraph.detection import LayaDetector

        detector = LayaDetector()
        query = Query(criteria={"person": "a person", "nothing": "no person, an empty scene"}, targets=["person"])
    else:
        detector = MotionDetector()
        query = Query(criteria={}, targets=["movement"], threshold=0.3)

    link = TransportNode(args.url, send=[Detection, EndOfStream])   # detections and the end go to the server
    graph = Graph([DecodeNode(fps=2.0), DetectionNode(detector, query), link], name="client")
    graph.subscribe(Detection, lambda d: print("client  detected  ", d.segment.index, d.short()))
    if not link.wait_connected(timeout=30):
        raise SystemExit("could not connect to %s" % args.url)

    source = StreamSource(graph, batch_s=5.0)
    with open(args.video, "rb") as f:
        while chunk := f.read(64 * 1024):
            source.feed(chunk)
    source.close(args.video)
    graph.close()                                          # EndOfStream goes to the server
    source.cleanup()

    response = link.wait(Response, timeout=args.timeout)   # the server's answer comes back
    for update in link.received(ContextUpdate):
        print("server  context   ", update.line)
    for call in link.received(ToolResponse):
        print("server  tool      ", call.name, call.arguments)
    print("server  response  ", response.text if response else "(none)")
    link.close()


def run_server(args):
    if args.llm == "qwen":
        from visiongraph.llm import LocalQwen

        llm = LocalQwen()
    else:
        llm = RulesLLM()
    alert = Tool("send_alert", "Notify the owner.", {"type": "object", "properties": {"message": {"type": "string"}}},
                 lambda a: print("server  ALERT     ", a.get("message")) or {"delivered": True})
    link = TransportNode("ws://%s:%d" % (args.host, args.port), server=True,
                         send=[ContextUpdate, ToolResponse, Response])        # results go back to the client
    planner = LLMNode(llm, "You watch a camera. Call send_alert if something was detected.",
                      "What the camera saw, one line per segment:\n{context}", toolset=[alert],
                      require_detection=False)   # answer even when nothing was detected
    graph = Graph([link, planner], name="server")     # received detections reach the LLMNode's context
    print("server  listening on ws://%s:%d" % (args.host, args.port))
    link.ended.wait()                                  # the client's EndOfStream
    graph.close()                                      # the LLMNode plans; its Response is sent back
    link.close()


def main():
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="role", required=True)
    c = sub.add_parser("client")
    c.add_argument("video")
    c.add_argument("--url", default="ws://127.0.0.1:8765")
    c.add_argument("--detector", choices=("motion", "laya"), default="motion")
    c.add_argument("--timeout", type=float, default=120)
    s = sub.add_parser("server")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--llm", choices=("rules", "qwen"), default="rules")
    args = p.parse_args()
    run_client(args) if args.role == "client" else run_server(args)


if __name__ == "__main__":
    main()
