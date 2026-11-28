# VisionNode

The `VisionNode` describes what happens in a clip, with a [model](models.md). By default it only runs on segments where the detector found something.

```python
from visiongraph.models import HostedModel
from visiongraph.vision import VisionNode

model = HostedModel()          # or OpenAIModel(...), or any Model; the AgentNode can share it
VisionNode(model, "You describe security camera footage precisely and briefly. "
                  "Describe what the people do, in at most 2 sentences.")
```

`VisionNode(model, system_prompt, *, max_new_tokens=200, max_frames=32, max_px=448, only_detected=True, prompt_template=..., segment_template=..., mode_hints=None)`

- **One prompt.** `system_prompt` is the only prompt you write: what to look at and how to describe it. It follows Pipecat's approach to its LLM step: one system instruction, and the rest comes from the context. Here the context is the clip, so the user message is built for you.
- **Input:** each `DetectionResult`, with its `.clip` (the frames the `DetectionNode` decoded). With `only_detected` (the default) it skips detections that found nothing.
- **Frames:** at most `max_frames` evenly spaced frames, longest edge at most `max_px`, go to `model.describe(frames, fps, system_prompt, prompt, max_new_tokens)`.
- **The user message** is the frames, then where the clip is and what the detector found:

        This clip is 00:10-00:14 of a longer recording (live video).
        An object detector checked this clip:
        Detected in a 4.0s clip: person (p=0.91).

- **`max_new_tokens`** can be a number or `{mode: number}`, so live (`REALTIME`) windows can be kept shorter to keep up.
- **Output:** a `VisionResult`, and `vision_s` and `vision_tokens` in the segment's timings.

Put the VisionNode **after** the `AgentNode` in the graph: the agent records each detection right away, then adds the description once the slower VisionNode has it.

!!! note "Advanced: the user message's templates"
    The text after the frames is `prompt_template` filled with `{segment}` and `{detection_summary}`; `{segment}` is `segment_template` filled with the segment's `{start}`, `{end}` and `{mode_hint}` (from `mode_hints`, `{mode: text}`). The defaults are `PROMPT_TEMPLATE`, `SEGMENT_TEMPLATE` and `MODE_HINTS` in `visiongraph.vision.node`. Change them only to reword that context (e.g. in another language); instructions belong in the system prompt.
