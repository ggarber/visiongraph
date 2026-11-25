"""The full loop on the server: Laya checks for a person, Qwen describes what happens, then Qwen
decides whether to call a tool. The context lines, tool calls and answer go back to the client.

    pip install "visiongraph[ws,laya,qwen]"
    python examples/alert_on_person/server.py                        # listens on ws://0.0.0.0:8765

Runs on a CUDA GPU, Apple Silicon (mps) or, slowly, the CPU. The first run downloads the models
(Laya's reader and Qwen3.5-2B, a few GB). Use QWEN_MODEL_ID=Qwen/Qwen3.5-0.8B on a small machine.
The LLM answers once the client stops (EndOfStream).
"""

import argparse
import logging
import os

from visiongraph import ContextUpdate, Graph, Response, ToolResponse
from visiongraph.detection import DetectionNode, LayaDetector, Query
from visiongraph.llm import LLMNode, LocalQwen, Tool, Toolset
from visiongraph.notify import CallbackChannel, Notifier
from visiongraph.transport import TransportNode
from visiongraph.video import DecodeNode
from visiongraph.vision import HostedVisionModel, VisionNode


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    qwen = LocalQwen(os.environ.get("QWEN_MODEL_ID", "Qwen/Qwen3.5-2B"))

    # At most 2 alerts per stream, and never the same one twice.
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

    link = TransportNode("ws://%s:%d" % (args.host, args.port), server=True,
                         send=[ContextUpdate, ToolResponse, Response])
    graph = Graph([
        link,
        DecodeNode(),
        DetectionNode(LayaDetector(), Query(criteria={"person": "a person", "nothing": "no person, an empty scene"},
                                            targets=["person"], threshold=0.6)),
        # The LLM node comes before the vision node: it records each detection right away,
        # then replaces the line once the (slower) description arrives.
        LLMNode(qwen, "You watch a home camera. If a person did something the owner should know about, "
                      "call send_alert once. Otherwise answer in one sentence without calling a tool.",
                "What the camera saw, one line per time window:\n{context}", toolset=Toolset([send_alert])),
        VisionNode(HostedVisionModel(qwen), "You describe security camera footage precisely and briefly.",
                   "Describe what the people do, in at most 2 sentences."),
    ], name="server")
    graph.subscribe(ContextUpdate, lambda u: print(u.line))
    graph.subscribe(Response, lambda r: print("Answer:", r.text, "| tools:", [c["name"] for c in r.tool_calls]))
    print("listening on ws://%s:%d" % (args.host, args.port), flush=True)
    link.ended.wait()
    graph.close()          # the LLM answers; its Response goes back to the client
    link.close()


if __name__ == "__main__":
    main()
