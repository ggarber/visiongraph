"""One agent split across two machines. This side plans: the client's detections are added to
the LLM's context, and its tool calls and answer go back to the client.

    pip install "visiongraph[ws]"
    python examples/distributed/server.py                            # listens on ws://0.0.0.0:8765

Planning: the default "rules" needs no model (it alerts when a chunk had something); --llm qwen
uses Qwen3.5 (pip install "visiongraph[qwen]"). Set TRACE=1 to trace this side.
"""

import argparse

from visiongraph import ContextUpdate, Graph, Response, ToolResponse
from visiongraph.llm import LLMNode, Tool
from visiongraph.transport import TransportNode


class RulesLLM:
    """Stands in for an LLM: alerts once if any context line has a detection, else answers."""

    def chat(self, messages, tools=None, **kw):
        if messages[-1]["role"] == "tool":
            return "Alerted the owner.", [], {"s": 0.0}
        lines = [l for l in messages[-1]["content"].splitlines() if l.startswith("<detection") and "nothing detected" not in l]
        if lines:
            return "", [{"id": "c1", "name": "send_alert", "arguments": {"message": "Seen: " + lines[0]}}], {"s": 0.0}
        return "Nothing happened.", [], {"s": 0.0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--llm", choices=("rules", "qwen"), default="rules")
    args = p.parse_args()

    if args.llm == "qwen":
        from visiongraph.llm import LocalQwen

        llm = LocalQwen()
    else:
        llm = RulesLLM()
    alert = Tool("send_alert", "Notify the owner.", {"type": "object", "properties": {"message": {"type": "string"}}},
                 lambda a: print("server  ALERT     ", a.get("message"), flush=True) or {"delivered": True})
    link = TransportNode("ws://%s:%d" % (args.host, args.port), server=True,
                         send=[ContextUpdate, ToolResponse, Response])        # results go back to the client
    planner = LLMNode(llm, "You watch a camera. Call send_alert if something was detected.",
                      "What the camera saw, one line per chunk:\n{context}", toolset=[alert],
                      require_detection=False)   # answer even when nothing was detected
    graph = Graph([link, planner], name="server")     # received detections reach the LLMNode's context
    print("server  listening on ws://%s:%d" % (args.host, args.port), flush=True)
    link.ended.wait()                                  # the client's EndOfStream
    graph.close()                                      # the LLMNode plans; its Response is sent back
    link.close()


if __name__ == "__main__":
    main()
