# visiongraph

**Agents that watch video.** visiongraph detects what's in a video, describes what happens, keeps a running context, and acts with tools. It does all of this as a graph of small nodes that pass data to each other over pub/sub.

```
fMP4 stream ──► StreamSource ──► DetectionNode ──► LLMNode ◄── VisionNode
                (segments)       (frames: await     (context,    (descriptions,
                                  segment.decode(),  tool loop)   only when detected)
                                  then labels)
```

- **Live or recorded.** Feed it a fragmented MP4 while it arrives and segments are analysed before the stream ends. A regular mp4 is cut by time once it's complete.
- **Cheap first.** A small detector looks at every segment. The vision model only describes segments where something was found.
- **Local models.** [Laya](https://pypi.org/project/laya/) for detection and Qwen3.5 (transformers) for vision and tool calling, on a GPU, Apple Silicon or the CPU. OpenAI works as a hosted vision model.
- **Camera to server in one command.** `visiongraph-client ws://server:8765` records the camera in 4 s chunks, and sends the seconds before and after a person appears. See [the default client](client.md).
- **Small and hackable.** About 1,500 lines. Detectors, vision models, LLMs and tools are small interfaces you can swap.

visiongraph only moves data between nodes. It knows nothing about HTTP, sessions or where the video comes from: your app builds a graph, feeds it video, and subscribes to the data it cares about.

## Install

```bash
pip install visiongraph                 # graph, video input, context, tool loop, notifications
pip install "visiongraph[laya,qwen]"    # + local detection (Laya) and Qwen3.5 for vision and tools
pip install "visiongraph[http]"         # + OpenAIVisionModel and WebhookChannel
pip install "visiongraph[ws]"           # + TransportNode over WebSocket (two machines)
pip install "visiongraph[yolo]"         # + YoloDetector (OpenCV, no PyTorch)
```

Python 3.10+, with `ffmpeg` and `ffprobe` on `PATH`.

## Where to go next

| page | what |
|---|---|
| [Concepts](concepts.md) | the graph, nodes, pub/sub, ordering, errors and threading |
| [Data](data.md) | the data types nodes pass around |
| [Video input](video.md) | `CameraSource`, `StreamSource`, `RingBuffer`, `InputVideoSegment.decode()` |
| [Detection](detection.md) | `ObjectDetectionNode`, `YoloDetector`, `LayaDetector`, writing your own |
| [Vision](vision.md) | `VisionModel`, `VisionNode` and its prompts |
| [LLM and context](llm.md) | `LLM`, `LocalQwen`, `Context` compaction, `LLMNode` |
| [Tools](tools.md) | `Tool`, `Toolset`, changing tools while the agent runs |
| [Notifications](notify.md) | `Notifier`, throttling, channels |
| [Transport](transport.md) | `TransportNode`: one agent split across two machines (e.g. camera and server) over WebSocket |
| [Default client](client.md) | `visiongraph-client`: camera ► ring buffer ► YOLO ► server, as a class or from the command line |
| [Tracing](tracing.md) | `TRACE=1`: log every item and every node that handles it |
| [Examples](examples.md) | runnable examples |
| [API reference](api.md) | generated from the docstrings |
| [Development](development.md) | tests, and building these docs |
