# LLM and context

## LLM

`LLM` is a chat model with two methods, using the OpenAI message and tool-schema shapes:

- `generate(messages, tools=None, video=None, max_new_tokens=512, thinking=None)` → `(text, stats)`
- `chat(messages, tools=None, max_new_tokens=512, thinking=None)` → `(content, tool_calls, stats)`

`LocalQwen(model_id="Qwen/Qwen3.5-2B", device="", thinking=False)` runs Qwen3.5 with transformers on cuda, mps or cpu (`pip install "visiongraph[qwen]"`). It parses Qwen's XML `<tool_call>` format (`parse_tool_calls`). One instance can serve both the vision node and the LLM node: a lock keeps one generation at a time on the shared GPU.

Generation stops at the end of the model's turn (`<|im_end|>`). The Qwen3.5 checkpoints only name `<|endoftext|>` as their end token, so without this the model ran on and wrote the next turns itself: made-up tool results and more tool calls, which were then executed. `parse_tool_calls` also keeps only the model's own turn (`own_turn`): anything after an invented `<tool_response>` or another speaker's turn is dropped.

## Context

`Context(summarize=None, compact_at=30, keep_recent=10)` is what the segments of a video produced, as lines of text in media-time order. Each window gets one line per kind of observation, marked with an XML tag that carries its time range (mm:ss into the video) and mode. The tags let the model tell what the object detector found from what the vision model described:

```
<detection start="00:00" end="00:10" mode="batch">person (p=0.93)</detection>
<perception start="00:00" end="00:10" mode="batch">One person in a dark jacket walks to the door ...</perception>
<detection start="00:10" end="00:20" mode="batch">nothing detected (p=0.08)</detection>
<error start="00:24" end="00:28" mode="realtime">could not decode this segment</error>
```

- **Kinds:** `add(segment, text, kind)` sets one kind of a window: `detection`, `perception`, `error`, or the default `observation`. It replaces that kind's earlier text and keeps the window's other kinds. The `LLMNode` writes `<detection>` for each `Detection` and adds `<perception>` beside it when the `VisionResult` arrives.
- **Order:** a window's lines always come in the same order: detection, perception, error, observation.
- **Escaping:** text is put on one line and `<`, `>` and `&` are escaped, so whatever a model wrote can't open or close a tag.
- **Wrapping:** the cerebrium planner wraps the whole timeline in `<timeline>…</timeline>`.

**Compaction** keeps a long stream's context small. When `compact_at` windows have piled up, the newest `keep_recent` stay as they are and the older ones are folded, with the previous summary, into one summary line by `summarize(previous, lines)`:

```
<summary start="00:00" end="01:20">One adult in a purple hoodie sat at the table the whole time ...</summary>
```

`llm_summarizer(llm, system_prompt, max_new_tokens=200)` builds that function from an `LLM`. If a summary fails, the lines are kept and the next segment retries; nothing is lost.

## LLMNode

`LLMNode(llm, system_prompt, prompt_template="{context}", toolset=None, context=None, max_turns=4, max_new_tokens=300, thinking=None, require_detection=True)`

- It **keeps the context**. For each segment it adds the detection's line, then replaces it with detection plus description once the `VisionResult` arrives, or with what went wrong. It publishes a `ContextUpdate` for each change.
- On `EndOfStream` it runs the **tool loop** once:
  1. The system prompt, then `prompt_template` filled with `{context}`, go to the model.
  2. Each tool call is published as `ToolRequest`, run, and published as `ToolResponse`; the result goes back to the model.
  3. This repeats for up to `max_turns`. The final answer is published as a `Response` with its tool calls and stats.
- A call already made with the same arguments isn't run again. Small models tend to repeat a call every turn.
- With `require_detection` (the default), it only answers when some segment had a detection.
- Tools: see [Tools](tools.md).

## Transcript and history

Two cheap, always-on records show the whole session as the planner saw it, for logging or storing:

- `node.transcript` is the conversation of the last tool loop: every message sent to the model and every reply, in order. It is `None` until the loop runs, and fills as the loop goes, so after a failure it holds what happened up to it.

    | Entry | Fields |
    | --- | --- |
    | system and user prompts | `role` (`system` or `user`), `content` |
    | a reply of the model | `role: "assistant"`, `turn`, `content` (raw, before cleaning), `tool_calls` `[{id, name, arguments}]`, `stats`; `repeated: True` when it only repeated calls already made, so the loop stopped without running them |
    | a tool result | `role: "tool"`, `turn`, `tool_call_id`, `name`, `content` (the result as sent, JSON text) |

- `context.history()` is everything the `Context` ever held, uncompacted, in the order it happened: `{"type": "line", "window", "start_s", "end_s", "text"}` per window (its latest line, kept after it was folded into a summary) and `{"type": "compaction", "windows", "summary", "start_s", "end_s", "error"}` per compaction (if it failed, `summary` is `None` and `error` says why). It costs one short string per window.

```python
node = LLMNode(llm, "You watch a door.", "Timeline:\n{context}", tools, Context(summarize, compact_at=30))
...  # run the graph
for m in node.transcript:
    print(m["role"], m.get("name") or "", m["content"][:80])
for e in node.context.history():
    print(e["text"] if e["type"] == "line" else "-- compacted %s: %s" % (e["windows"], e["summary"]))
```
