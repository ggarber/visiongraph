# Vision

The vision step describes what happens in a clip. By default it only runs on segments where the detector found something.

## VisionModel

`VisionModel.describe(frames, fps, system, prompt, max_new_tokens)` returns `(text, stats)`.

- `HostedVisionModel(llm)`: a model in this process, through an `LLM` that reads video. Usually `LocalQwen`, the same instance the `LLMNode` uses. It passes an even number of frames, which Qwen needs.
- `OpenAIVisionModel(model="gpt-4.1-mini", api_key=None)`: an OpenAI chat model, with the frames as JPEG images (`pip install "visiongraph[http]"`, `OPENAI_API_KEY`).

## VisionNode

`VisionNode(model, system_prompt, instructions, prompt_template=..., segment_template=..., mode_hints=None, max_new_tokens=200, max_frames=32, max_px=448, only_detected=True)`

- The prompt is `prompt_template` filled with `{segment}`, `{detection_summary}` and `{instructions}`.
  - `{segment}` is `segment_template` with the segment's `{start}`, `{end}` and `{mode_hint}`, e.g. "This clip is 00:10-00:14 of a longer recording (live video)."
- `max_new_tokens` can be a number or `{mode: number}`, so live (`REALTIME`) windows can be kept shorter to keep up.
- It publishes a `VisionResult`, and records `vision_s` and `vision_tokens` in the segment's timings.
