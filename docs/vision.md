# VisionNode

The `VisionNode` describes what happens in a clip, with a [model](models.md). By default it only runs on segments where the detector found something.

```python
from visiongraph.models import HostedModel
from visiongraph.vision import VisionNode

model = HostedModel()          # or OpenAIModel(...), or any Model; the AgentNode can share it
VisionNode(model, "You describe security camera footage precisely and briefly.",
           "Describe what the people do, in at most 2 sentences.")
```

`VisionNode(model, system_prompt, instructions, prompt_template=..., segment_template=..., mode_hints=None, max_new_tokens=200, max_frames=32, max_px=448, only_detected=True)`

- **Input:** each `DetectionResult`, with its `.clip` (the frames the `DetectionNode` decoded). With `only_detected` (the default) it skips detections that found nothing.
- **Frames:** at most `max_frames` evenly spaced frames, longest edge at most `max_px`, go to `model.describe(frames, fps, system_prompt, prompt, max_new_tokens)`.
- **The prompt** is `prompt_template` filled with `{segment}`, `{detection_summary}` and `{instructions}`.
    - `{segment}` is `segment_template` with the segment's `{start}`, `{end}` and `{mode_hint}` (from `mode_hints`), e.g. "This clip is 00:10-00:14 of a longer recording (live video)."
- **`max_new_tokens`** can be a number or `{mode: number}`, so live (`REALTIME`) windows can be kept shorter to keep up.
- **Output:** a `VisionResult`, and `vision_s` and `vision_tokens` in the segment's timings.

Put the VisionNode **after** the `AgentNode` in the graph: the agent records each detection right away, then adds the description once the slower VisionNode has it.
