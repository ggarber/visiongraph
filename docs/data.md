# Data

The objects nodes pass to each other are plain dataclasses in `visiongraph.data`, re-exported from `visiongraph`. An app can define and publish its own types the same way.

| type | published by | what |
|---|---|---|
| `InputVideoSegment` | `video.CameraSource`, `video.StreamSource` (or you) | a piece of video: `index`, `mode` (`BATCH` for recorded video, `REALTIME` for live), `start_s`, `end_s`, the file, per-step `timings` |
| `ReleasedSegment` | `video.RingBuffer` | a segment let through around a detection (`segment`, mode `BATCH` for stored ones, `REALTIME` for live). A TransportNode sends it as a plain `InputVideoSegment` |
| `VideoClip` | `InputVideoSegment.decode()`, published by `detection.DetectionNode` | the segment's frames (PIL images), sampled once and shared by every model, with their times |
| `Detection` | `detection.DetectionNode` | `label_probabilities`, `detected`, `probability`; helpers `objects()`, `short()`, `summary()` |
| `VisionResult` | `vision.VisionNode` | the vision model's description of the segment |
| `ContextUpdate` | `llm.LLMNode` | the context line for a segment (published again when the line changes) |
| `ToolRequest` / `ToolResponse` | `llm.LLMNode` | each tool call, before and after it runs |
| `Response` | `llm.LLMNode` | the final answer and the tool calls, once the stream ended, with `stats` |
| `EndOfStream` | `Graph.close()` | no more input |
| `Error` | the graph | a handler raised |

Times in the data are **seconds of media from the start of the stream**. `fmt_time(s)` formats them as `mm:ss`.
