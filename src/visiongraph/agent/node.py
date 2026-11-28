"""The AgentNode: keeps the context of the stream and answers once it ends, calling tools."""

import json
import logging
import time

from ..data import (ContextUpdate, DetectionResult, End, Error, AgentResult, ToolRequest, ToolResponse,
                    VisionResult)
from ..graph import Node
from .context import Context
from .tools import Toolset

log = logging.getLogger(__name__)


def _clean(text):
    """The final answer without tool-call markup the model wrote as text (a half-formed
    <function=...> call, sometimes after a made-up "user" turn)."""
    for marker in ("<tool_call>", "<function="):
        text = text.split(marker, 1)[0]
    lines = [line for line in text.strip().splitlines() if line.strip() not in ("user", "assistant")]
    return "\n".join(lines).strip()


def error_text(error):
    return "could not decode this segment" if isinstance(error.exception, ValueError) else "analysis failed"


class AgentNode(Node):
    """Adds one context line per segment: the detection, then (replacing it) the detection plus
    the vision result, or what went wrong (`error_text`). Publishes ContextUpdate for each.

    On End it runs the tool loop once: the system prompt, then `prompt_template` with
    {context}; each tool call is published as ToolRequest and ToolResponse (awaited, so
    subscribers see each one as it happens), and the final answer as AgentResult. The handlers and
    `respond()` are coroutines; the model and the tools are called synchronously. With `require_detection` (the default) it only answers when some segment had a
    detection.

    Tools: `toolset` is a Toolset or an iterable of Tools (or None). The set is `node.tools` and can
    be changed at any time, from any thread, with node.tools.add / remove / update / clear: the tool
    loop reads it at every turn, so a change made while it runs (even by one of its tools) is
    offered to the model on its next turn. A tool removed mid-loop answers {"error": "unknown tool"}.

    Transcript: `node.transcript` is the conversation of the last tool loop, every message sent to
    the model and every reply, in order (None until the loop runs; filled as it goes, so it holds
    what happened up to a failure too). Each entry is a dict:
      {"role": "system" | "user", "content"}
      {"role": "assistant", "turn", "content", "tool_calls": [{id, name, arguments}], "stats",
       "repeated"?}  the model's raw reply; "repeated": True when it only repeated calls already
                     made, so the loop stopped without running them
      {"role": "tool", "turn", "tool_call_id", "name", "content"}  the result as sent (JSON text)
    Together with `context.history()` (every context line, also those compacted since) it is the
    whole session as the planner saw it."""

    def __init__(self, model, system_prompt, prompt_template="{context}", toolset=None, context=None,
                 max_turns=4, max_new_tokens=300, thinking=None, require_detection=True, error_text=error_text):
        self.model = model
        self.system_prompt = system_prompt
        self.prompt_template = prompt_template
        self.tools = Toolset.of(toolset)
        self.context = context if context is not None else Context()
        self.max_turns = max_turns
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking
        self.require_detection = require_detection
        self.error_text = error_text
        self.detected = False
        self.transcript = None

    def setup(self):
        self.subscribe(DetectionResult, self.on_detection)
        self.subscribe(VisionResult, self.on_vision)
        self.subscribe(Error, self.on_error)
        self.subscribe(End, self.on_end)

    async def _line(self, segment, text, kind):
        if segment is not None:
            await self.publish(ContextUpdate(self.context.add(segment, text, kind), segment))

    async def on_detection(self, d):
        self.detected = self.detected or d.detected
        await self._line(d.segment, d.short(), "detection")

    async def on_vision(self, v):
        await self._line(v.segment, v.text, "perception")

    async def on_error(self, e):
        await self._line(e.segment, self.error_text(e), "error")

    async def on_end(self, _):
        if self.require_detection and not self.detected:
            return
        await self.publish(await self.respond())

    @property
    def toolset(self):
        """The same Toolset as `tools` (the name used before tools could change at runtime)."""
        return self.tools

    async def respond(self):
        """The tool loop (a coroutine, run on the graph's loop): each ToolRequest and ToolResponse
        is dispatched as it happens; returns the AgentResult."""
        started = time.monotonic()
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": self.prompt_template.format(context=self.context.text())}]
        calls = []
        done = set()  # (name, arguments) already run: small models tend to repeat a call every turn
        summary = ""
        llm_s = tool_s = 0.0
        tokens = []
        transcript = self.transcript = [dict(m) for m in messages]
        for turn in range(self.max_turns):
            schemas = self.tools.schemas()  # every turn: the set may have changed since the last one
            content, tool_calls, stats = self.model.chat(messages, tools=schemas, max_new_tokens=self.max_new_tokens,
                                                       thinking=self.thinking)
            llm_s += stats["s"]
            tokens.append(stats)
            reply = {"role": "assistant", "turn": turn, "content": content, "stats": stats, "tool_calls": [
                {"id": tc.get("id"), "name": tc["name"], "arguments": tc["arguments"]} for tc in tool_calls or ()]}
            transcript.append(reply)
            if not tool_calls:
                summary = content
                break
            if all((tc["name"], json.dumps(tc["arguments"], sort_keys=True)) in done for tc in tool_calls):
                reply["repeated"] = True
                summary = content or "Done: the last turn only repeated tool calls already made."
                break
            messages.append({"role": "assistant", "content": content, "tool_calls": [
                {"type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                for tc in tool_calls
            ]})
            for tc in tool_calls:
                key = (tc["name"], json.dumps(tc["arguments"], sort_keys=True))
                if key in done:  # don't run it twice (e.g. notify the same person again)
                    result = {"skipped": "already called with these arguments"}
                else:
                    done.add(key)
                    await self.publish(ToolRequest(tc["id"], tc["name"], tc["arguments"]))
                    t0 = time.monotonic()
                    result = self.tools.call(tc["name"], tc["arguments"])
                    tool_s += time.monotonic() - t0
                    calls.append({"name": tc["name"], "arguments": tc["arguments"], "result": result})
                    await self.publish(ToolResponse(tc["id"], tc["name"], tc["arguments"], result))
                message = {"role": "tool", "content": json.dumps(result)}
                messages.append(message)
                transcript.append(dict(message, turn=turn, tool_call_id=tc.get("id"), name=tc["name"]))
        else:
            summary = "Stopped after %d turns." % self.max_turns

        summary = _clean(summary) or (
            "Called %s." % ", ".join(c["name"] for c in calls) if calls else "No action.")
        log.info("AgentResult (%.2fs): %s | tools=%s", time.monotonic() - started, summary, [c["name"] for c in calls])
        return AgentResult(summary, calls, {"llm_s": round(llm_s, 2), "tokens": tokens, "tools_s": round(tool_s, 2)})
