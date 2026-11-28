---
hide:
  - navigation
  - toc
---

<div class="vg-hero" markdown>

# Vision<span class="vg-accent">Graph</span>

<p class="vg-tagline">Agents that watch video. Detect what's in a stream, describe what happens, keep a running context and act with tools, as a small graph of nodes.</p>

[Get started](getting-started.md){ .md-button .md-button--primary }
[Examples](examples.md){ .md-button }
[GitHub](https://github.com/ggarber/claudecam/tree/main/visiongraph){ .md-button }

</div>

```python
graph = Graph([
    MediaSource(),                                   # the camera, in 4 s segments
    DetectionNode(YoloDetector(), Query(...)),       # cheap check on every segment
    AgentNode(model, "You watch a camera. ..."),     # timeline, tools, the answer
    VisionNode(model, "Describe what happens."),     # only where something was found
])
```

<div class="grid cards" markdown>

-   :material-video-outline:{ .lg } **Live or recorded**

    ---

    Feed it a camera or a fragmented MP4 while it arrives: segments are analysed before the stream ends.

-   :material-filter-variant:{ .lg } **Cheap first**

    ---

    A small detector looks at every segment; the model only describes the ones where something was found.

-   :material-chip:{ .lg } **Local or hosted models**

    ---

    Laya or YOLO and Qwen3.5 (`HostedModel`) on a GPU, Apple Silicon or the CPU, or OpenAI for detection and the model.

-   :material-robot-outline:{ .lg } **Agents with tools and memory**

    ---

    The `AgentNode` keeps a tagged timeline, calls tools, sends throttled alerts and remembers across sessions.

-   :material-lan-connect:{ .lg } **Camera to server**

    ---

    `visiongraph-client ws://server:8765` records the camera and sends the seconds around each detection.

-   :material-puzzle-outline:{ .lg } **Small and hackable**

    ---

    About 2,500 lines. Detectors, models, memory and tools are small interfaces you can swap.

</div>

## How it fits together

```
media ──► MediaSource /  ──► DetectionNode ──► AgentNode ◄── VisionNode
          StreamSource       (frames: await     (context,    (descriptions,
          (segments)          segment.decode(),  tool loop)   only when detected)
                              then labels)            model ──────┘ (one Model serves both)
```

VisionGraph only moves events between nodes. It knows nothing about HTTP, sessions or where the media comes from: your app builds a graph, feeds it media, and subscribes to the data it cares about.

## Install

```bash
pip install visiongraph                 # graph, media input, context, tool loop, notifications
pip install "visiongraph[laya,qwen]"    # + local detection (Laya) and Qwen3.5 (HostedModel) for vision and tools
pip install "visiongraph[http]"         # + OpenAIModel, OpenAIDetector and WebhookChannel
pip install "visiongraph[ws]"           # + TransportNode over WebSocket (two machines)
pip install "visiongraph[yolo]"         # + YoloDetector (OpenCV, no PyTorch)
pip install "visiongraph[memory]"       # + ChromaMemory (memory across sessions, in-process vector store)
```

Python 3.10+, with `ffmpeg` and `ffprobe` on `PATH`. Start with [Getting started](getting-started.md): a whole agent that runs without a GPU or an API key.

## Where to go next

| page | what |
|---|---|
| [Getting started](getting-started.md) | install, a first agent that runs anywhere, and how to make it real |
| [Concepts](concepts.md) | the graph, nodes, pub/sub, ordering, the lifecycle (`Begin`, `End`, `close()`), errors and threading |
| [Data](data.md) | the data types nodes pass around |
| **Input and Output** | |
| [Camera](camera.md) | `MediaSource`: a camera or a file, in chunks |
| [Stream](stream.md) | `StreamSource`, `MediaSegment.decode()`, `RingBuffer` |
| [Transport](transport.md) | `TransportNode`: one agent split across two machines (e.g. camera and server) over WebSocket |
| [Default client](client.md) | `visiongraph-client`: camera ► ring buffer ► YOLO ► server, as a class or from the command line |
| **Nodes** | |
| [Detection](detection.md) | `DetectionNode`, `ObjectDetectionNode`; `LayaDetector`, `YoloDetector`, `OpenAIDetector`, writing your own |
| [VisionNode](vision.md) | `VisionNode(model, ...)` and its prompts |
| [AgentNode](agent.md) | `AgentNode(model, ...)`: its [context](agent.md#context) (compaction, transcript) and [tools](agent.md#tools) |
| [Memory](memory.md) | what the AgentNode keeps across sessions: `ChromaMemory`, recall into the prompt, `remember` / `recall` tools, memory with your own tools |
| [Notifications](notify.md) | part of AgentNode: `Notifier`, throttling, channels, for the alerts its tools send |
| [Models](models.md) | `Model`, `HostedModel`, `OpenAIModel`, credentials |
| [Tracing](tracing.md) | `TRACE=1`: log every item and every node that handles it |
| [Examples](examples.md) | runnable examples |
| [API reference](api.md) | generated from the docstrings |
| [Development](development.md) | tests, and building these docs |
