"""The full loop: Laya detects, Qwen describes what happens, then Qwen decides whether to call a tool.

    pip install "visiongraph[laya,qwen]"
    python examples/alert_on_person.py video.mp4

Runs on a CUDA GPU, Apple Silicon (mps) or, slowly, the CPU. The first run downloads the models
(Laya's reader and Qwen3.5-2B, a few GB). Use QWEN_MODEL_ID=Qwen/Qwen3.5-0.8B on a small machine.
"""

import logging
import os
import sys

from visiongraph import ContextUpdate, Graph, Response
from visiongraph.detection import DetectionNode, LayaDetector, Query
from visiongraph.llm import LLMNode, LocalQwen, Tool, Toolset
from visiongraph.notify import CallbackChannel, Notifier
from visiongraph.video import DecodeNode, StreamSource
from visiongraph.vision import HostedVisionModel, VisionNode


def main(path):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    qwen = LocalQwen(os.environ.get("QWEN_MODEL_ID", "Qwen/Qwen3.5-2B"))
    detector = LayaDetector()

    # At most 2 alerts per video, and never the same one twice.
    notifier = Notifier([CallbackChannel(lambda n: print("\n*** ALERT [%s] %s\n" % (n["severity"], n["message"])))],
                        max_per_video=2)
    send_alert = Tool(
        "send_alert", "Notify the owner about something that needs attention.",
        {"type": "object", "properties": {
            "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
            "message": {"type": "string", "description": "One sentence for the owner."}},
         "required": ["severity", "message"]},
        lambda args: notifier.send(args.get("severity", "info"), args.get("message", "")),
    )

    graph = Graph([
        DecodeNode(),
        DetectionNode(detector, Query(criteria={"person": "a person", "nothing": "no person, an empty scene"},
                                      targets=["person"], threshold=0.6)),
        # The LLM node comes before the vision node: it records each detection right away,
        # then replaces the line once the (slower) description arrives.
        LLMNode(qwen, "You watch a home camera. If a person did something the owner should know about, "
                      "call send_alert once. Otherwise answer in one sentence without calling a tool.",
                "What the camera saw, one line per time window:\n{context}", toolset=Toolset([send_alert])),
        VisionNode(HostedVisionModel(qwen), "You describe security camera footage precisely and briefly.",
                   "Describe what the people do, in at most 2 sentences."),
    ])
    graph.subscribe(ContextUpdate, lambda u: print(u.line))
    graph.subscribe(Response, lambda r: print("Answer:", r.text, "| tools:", [c["name"] for c in r.tool_calls]))

    source = StreamSource(graph)
    with open(path, "rb") as f:
        while True:
            chunk = f.read(64 * 1024)
            if not chunk:
                break
            source.feed(chunk)
    source.close(path)
    graph.close()
    source.cleanup()


if __name__ == "__main__":
    main(sys.argv[1])
