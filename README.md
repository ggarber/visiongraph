# visiongraph

Agents that watch video. visiongraph detects what's in a video, describes what happens, keeps a running context, and acts with tools, as a graph of small nodes that talk over pub/sub. Think [pipecat](https://github.com/pipecat-ai/pipecat), but for video, and a graph instead of a fixed pipeline.

- **Live or recorded.** Feed it a fragmented MP4 while it arrives (a camera stream, an upload) and segments are analysed before the stream ends. A regular mp4 is cut by time once it's complete.
- **Cheap first.** A small detector looks at every segment; the vision model only describes segments where something was found.
- **Local models.** [Laya](https://pypi.org/project/laya/) for detection and Qwen3.5 (transformers) for vision and tool calling, on one GPU, Apple Silicon or the CPU. OpenAI works as a hosted vision model.
- **Camera to server in one command.** `visiongraph-client ws://server:8765` records the default camera in 4 s chunks, runs YOLO, and sends the seconds before and after a person appears (see [the default client](docs/client.md)).
- **Small and hackable.** About 2,000 lines. The core needs only Pillow and ffmpeg. Detectors, vision models and LLMs are small interfaces you can swap for your own.

visiongraph only moves data between nodes. It knows nothing about HTTP, sessions or where the video comes from: your app builds a graph, feeds it video, and subscribes to the data it cares about.

## Install

```bash
pip install visiongraph                 # the core: graph, video input, context, tool loop, notifications
pip install "visiongraph[laya,qwen]"    # + local detection (Laya) and Qwen3.5 for vision and tools
pip install "visiongraph[http]"         # + OpenAIVisionModel and WebhookChannel
pip install "visiongraph[ws]"           # + TransportNode over WebSocket (two machines)
pip install "visiongraph[yolo]"         # + YoloDetector (OpenCV, no PyTorch)
```

Python 3.10+, with `ffmpeg` and `ffprobe` on `PATH`. Until it's on PyPI, install from this folder: `pip install -e "./visiongraph[laya,qwen]"`.

## The idea

```
StreamSource: fMP4 bytes -> InputVideoSegment, pushed into the graph

Graph (one dispatch thread, running an asyncio loop):
  InputVideoSegment -> DetectionNode -> VideoClip (await segment.decode()), then Detection (.clip set)
  Detection         -> LLMNode       (adds the segment's context line) -> ContextUpdate
  Detection         -> VisionNode    (only if detected) -> VisionResult
  VisionResult      -> LLMNode       (replaces the line with detection + description) -> ContextUpdate
  EndOfStream       -> LLMNode       (tool loop on the context) -> ToolRequest, ToolResponse, Response
```

- **Nodes subscribe to data types and publish data objects.** A node doesn't know who consumes what it publishes, so nodes can be added, removed or swapped without touching the others.
- **One dispatch thread per graph**, running an asyncio event loop. Items pushed from outside (`graph.push`) are queued and handled one at a time, in order. Handlers are plain functions or `async def` coroutines, awaited one after the other. `await self.publish(item)` dispatches to every subscriber right away, depth first (a `publish` that isn't awaited is dispatched as soon as the handler returns), so one segment goes through the whole graph before the next one starts. Handlers never run at the same time, and nodes need no locks.
- **Segments decode themselves.** `clip = await segment.decode(fps, max_count, max_px)` runs ffmpeg in a worker thread once per set of options; every node asking for the same options shares that clip.
- **Subscribers are called in the order the nodes were added.** Put nodes that must see an item first earlier in the list. For example, a node that reports a detection goes before the `VisionNode` that spends seconds describing it.
- **A handler that raises doesn't stop the graph.** An `Error` (node, data, exception, segment) is published instead, and the item's other subscribers still get it.

## Data (`data.py`)

| type | published by | what |
|---|---|---|
| `InputVideoSegment` | `video.StreamSource` (or you) | a piece of video: index, `batch`/`realtime` mode, start/end, file, per-step `timings` |
| `VideoClip` | `InputVideoSegment.decode()`, published by `detection.DetectionNode` | the segment's frames, sampled once and shared by every model |
| `Detection` | `detection.DetectionNode` | label probabilities, `detected`, `objects()`, `short()`, `summary()` |
| `VisionResult` | `vision.VisionNode` | the vision model's description of the segment |
| `ContextUpdate` | `llm.LLMNode` | the context line for a segment |
| `ToolRequest` / `ToolResponse` | `llm.LLMNode` | each tool call, before and after it runs |
| `Response` | `llm.LLMNode` | the final answer and the tool calls, once the stream ended |
| `EndOfStream` | `Graph.close()` | no more input |
| `Error` | the graph | a handler raised |

They are plain dataclasses. An app can define and publish its own types the same way.

## Packages

| package | what |
|---|---|
| `graph.py` | `Node`, `Graph` |
| `video/` | `CameraSource`: records a camera (or a file) with ffmpeg in chunks (4 s by default). `RingBuffer`: keeps the last seconds and releases them, then the live video, around detections. `StreamSource`: cuts a fragmented MP4 into segments while it arrives (batch windows for recorded video, shorter realtime windows for live video), or a regular mp4 by time once it's complete. (A segment decodes itself into frames: `await segment.decode()`.) |
| `detection/` | `Detector` interface and `Query` (labels, targets, threshold). `LayaDetector`: Laya in-process, reading a contact sheet of the frames. `DetectionNode` (decodes each segment, publishes the clip and the detection). `ObjectDetectionNode(objects)`: is any of these objects in a segment, on a client or a server; `YoloDetector` (OpenCV DNN, COCO classes) by default |
| `vision/` | `VisionModel` interface. `HostedVisionModel` runs a model in this process (e.g. Qwen3.5 through `llm.LocalQwen`); `OpenAIVisionModel` calls OpenAI with the frames as images. `VisionNode` (by default only for segments where something was detected) |
| `llm/` | `LLM` interface and `LocalQwen` (Qwen3.5 with transformers, plus its `<tool_call>` parser). `Tool` / `Toolset`. `Context`: tagged lines per window (`<detection>`, `<perception>`, with start, end and mode), compacted into a running summary by the LLM when it grows. `LLMNode`: keeps the context and, at the end, runs the tool loop |
| `transport/` | `TransportNode`: one graph in two processes, over a WebSocket |
| `client.py` | `Client` and the `visiongraph-client` command: CameraSource ► RingBuffer ► ObjectDetectionNode ► TransportNode |
| `notify.py` | `Notifier`: throttles what an agent sends (at most N per video, no near-duplicates) and fans it out to channels (`WebhookChannel`, `CallbackChannel`) |
| `device.py` | picks cuda, mps or cpu |

## Tools

The `LLMNode` (the planning step) gets its tools when it is built, as a list of `Tool`s or a `Toolset`, and they can be changed at any time after: from any thread, or from inside a tool while the step's tool loop runs. The loop reads the set at every turn, so a change is offered to the model on its next turn.

```python
node = LLMNode(qwen, "You watch a camera.", toolset=[alert])            # a list or a Toolset
node.tools.add(Tool("open_gate", "Open the gate.", {"type": "object"}, open_gate))
node.tools.update("send_alert", description="Notify the owner, only for intruders.")
node.tools.remove("open_gate")
```

`Toolset` is thread-safe: `add(tool, replace=False)` (a duplicate name raises `ValueError`), `remove(name)`, `update(name, **fields)` (atomic; also renames), `clear()`, `get`, `names`, `in`, `len`. A tool removed while the loop runs answers `{"error": "unknown tool"}` if the model still calls it.

## Two machines, and tracing

- A **`TransportNode`** (`visiongraph.transport`, `pip install "visiongraph[ws]"`) connects a graph to a graph in another process over a WebSocket, forwarding data and media both ways. One agent can then run part on a camera (decode, detect) and part on a server (describe, plan). It is one node for both sides; `server=True` only makes it listen. See [docs/transport.md](docs/transport.md) and `examples/distributed/`.
- **`TRACE=1`** logs every item published in a graph and every node that handles it. See [docs/tracing.md](docs/tracing.md).

## The default client

A camera client ready to run, as a class or from the command line (`pip install "visiongraph[ws,yolo]"`):

```
CameraSource ──► RingBuffer ──► ObjectDetectionNode ──► TransportNode ═══► server
(4 s chunks)     (last 8 s)     (YOLO: "person")        (WebSocket)
```

```bash
visiongraph-client ws://server:8765 --objects person,dog      # or: python -m visiongraph.client ...
```

```python
from visiongraph.client import Client
Client("ws://server:8765", objects=["person"]).run()            # until Ctrl-C
```

While nothing is detected, it keeps the last 8 s and sends nothing. When something is detected, it sends those 8 s (mode `batch`), then the live chunks (mode `realtime`) until nothing has been seen for 15 s. The server receives plain `InputVideoSegment`s and its answers are printed. See [docs/client.md](docs/client.md).

## Examples

One folder per example in [`examples/`](examples/), each with a `server.py` (the analysis) and a `client.py` (the camera, or `--source video.mp4`):

- [`print_detections/`](examples/print_detections/): a detector and a node of your own on the server, no model or GPU needed; the client sends every chunk.
- [`alert_on_person/`](examples/alert_on_person/): the default client (YOLO) sends the video around each person; the server runs the full loop: Laya detects, Qwen describes, and Qwen decides whether to call a `send_alert` tool (throttled by a `Notifier`).
- [`distributed/`](examples/distributed/): the client detects objects and sends only the detections; the server plans with them in its context.
- [`occupancy/`](examples/occupancy/): the client sends its YOLO detections with their boxes; the server counts people per chunk, alerts over a limit (throttled by a `Notifier`) and answers with the totals.
- [`dynamic_tools/`](examples/dynamic_tools/): a planner whose tools change while it runs: calling `arm` adds `sound_alarm` mid tool loop, or a timer arms it from another thread.

```bash
python examples/print_detections/server.py                  # ws://0.0.0.0:8765
python examples/print_detections/client.py --source video.mp4
```

One process, without a server:

```python
from visiongraph import Graph, Response
from visiongraph.detection import DetectionNode, LayaDetector, Query
from visiongraph.llm import LLMNode, LocalQwen, Tool, Toolset
from visiongraph.video import StreamSource
from visiongraph.vision import HostedVisionModel, VisionNode

qwen = LocalQwen("Qwen/Qwen3.5-2B")
alert = Tool("send_alert", "Notify the owner.", {"type": "object", "properties": {"message": {"type": "string"}}},
             lambda args: print("ALERT", args["message"]) or {"ok": True})
graph = Graph([
    DetectionNode(LayaDetector(), Query(criteria={"person": "a human being", "nothing": "an empty scene"},
                                        targets=["person"], threshold=0.8)),
    LLMNode(qwen, "You watch a camera. Call send_alert if someone is there.", toolset=Toolset([alert])),
    VisionNode(HostedVisionModel(qwen), "Describe what people do.", "In 2 sentences."),
])
graph.subscribe(Response, lambda r: print(r.text, r.tool_calls))

source = StreamSource(graph, buffered_s=None)
with open("clip.mp4", "rb") as f:
    while chunk := f.read(64 * 1024):   # e.g. as a request body arrives
        source.feed(chunk)
source.close("clip.mp4")   # cuts it by time if it isn't a fragmented MP4
graph.close()               # EndOfStream, then waits for the answer
source.cleanup()
```

## Documentation

The full docs are Markdown in [`docs/`](docs/index.md): concepts, every step, tools, notifications, examples and an API reference generated from the docstrings. They build into an HTML site with [MkDocs](https://www.mkdocs.org/) (Material theme, [mkdocstrings](https://mkdocstrings.github.io/) for the API):

```bash
make docs          # HTML into site/   (uv run --group docs mkdocs build --strict)
make docs-serve    # live preview at http://127.0.0.1:8000
```

## Tests

No models needed (the video tests need ffmpeg):

```bash
pip install -e . && python -m unittest discover tests     # or: uv run python -m unittest discover tests
```

## License

MIT, see [LICENSE](LICENSE).
