"""The LLM node: one context line per segment, and the tool loop at the end of the stream."""

import unittest

from visiongraph import Detection, Graph, InputVideoSegment, Response, ToolResponse, VisionResult
from visiongraph.data import ContextUpdate
from visiongraph.llm import LLMNode, Tool, Toolset, parse_tool_calls


def detection(seg, detected=True):
    return Detection(detected, 0.9 if detected else 0.1, {"person": 0.9 if detected else 0.1}, ["person"], {},
                     4.0, segment=seg)


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def chat(self, messages, **kw):
        self.prompts.append(messages)
        content, calls = self.replies.pop(0)
        return content, calls, {"s": 0.1}


class LLMNodeTest(unittest.TestCase):
    def run_graph(self, llm, items, tools=()):
        out = []
        node = LLMNode(llm, "system", "Timeline:\n{context}", Toolset(tools))
        g = Graph([node])
        for t in (ContextUpdate, ToolResponse, Response):
            g.subscribe(t, out.append)
        for item in items:
            g.push(item)
        g.close(5)
        return node, out

    def test_lines_and_tool_loop(self):
        seen = []
        alert = Tool("send_alert", "Alert", {"type": "object"}, lambda a: seen.append(a) or {"ok": True})
        call = {"id": "c1", "name": "send_alert", "arguments": {"message": "hi"}}
        llm = FakeLLM([("", [call]), ("", [call]), ("Alerted.", [])])
        s0, s1 = InputVideoSegment(0, "batch", 0.0, 10.0), InputVideoSegment(1, "realtime", 10.0, 14.0)
        d1 = detection(s1)
        node, out = self.run_graph(llm, [detection(s0, False), d1, VisionResult("A man waves.", s1, d1)], [alert])
        self.assertEqual(node.context.lines(), ["[00:00-00:10 batch] nothing detected (p=0.10)",
                                                "[00:10-00:14 realtime] person (p=0.90): A man waves."])
        self.assertIn("person (p=0.90): A man waves.", llm.prompts[0][1]["content"])
        self.assertEqual(seen, [{"message": "hi"}])  # the repeated call isn't run again
        response = out[-1]
        self.assertEqual((response.text, [c["name"] for c in response.tool_calls]), ("Done: the last turn only "
                         "repeated tool calls already made.", ["send_alert"]))
        self.assertEqual(sum(isinstance(o, ToolResponse) for o in out), 1)

    def test_no_response_without_detection(self):
        node, out = self.run_graph(FakeLLM([]), [detection(InputVideoSegment(0, "batch", 0.0, 10.0), False)])
        self.assertFalse(any(isinstance(o, Response) for o in out))


class ParseToolCallsTest(unittest.TestCase):
    def test_qwen_xml_calls(self):
        text = ("Someone is at the door.\n<tool_call>\n<function=send_alert>\n<parameter=severity>\nwarning\n"
                "</parameter>\n<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>")
        content, calls = parse_tool_calls(text)
        self.assertEqual(content, "Someone is at the door.")
        self.assertEqual([(c["name"], c["arguments"]) for c in calls], [("send_alert", {"severity": "warning", "count": 2})])


if __name__ == "__main__":
    unittest.main()
