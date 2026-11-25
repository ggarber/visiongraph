# LLM and context

## LLM

`LLM` is a chat model with two methods, using the OpenAI message and tool-schema shapes:

- `generate(messages, tools=None, video=None, max_new_tokens=512, thinking=None)` → `(text, stats)`
- `chat(messages, tools=None, max_new_tokens=512, thinking=None)` → `(content, tool_calls, stats)`

`LocalQwen(model_id="Qwen/Qwen3.5-2B", device="", thinking=False)` runs Qwen3.5 with transformers on cuda, mps or cpu (`pip install "visiongraph[qwen]"`). It parses Qwen's XML `<tool_call>` format (`parse_tool_calls`). One instance can serve both the vision node and the LLM node: a lock keeps one generation at a time on the shared GPU.

## Context

`Context(summarize=None, compact_at=30, keep_recent=10)` is what the segments of a video produced, as lines of text, one per segment, in media-time order:

```
[00:00-00:10 batch] person (p=0.93): One person in a dark jacket walks to the door ...
[00:10-00:20 batch] nothing detected (p=0.08)
[00:24-00:28 realtime] could not decode this segment
```

**Compaction** keeps a long stream's context small. When `compact_at` lines have piled up, the newest `keep_recent` stay as they are and the older ones are folded, with the previous summary, into one summary line by `summarize(previous, lines)`:

```
[00:00-01:20 summary] One adult in a purple hoodie sat at the table the whole time ...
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
