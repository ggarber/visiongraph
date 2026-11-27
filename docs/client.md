# The default client

`visiongraph.client` is a ready-made camera client. It records the default camera, keeps the last seconds in a ring buffer, detects objects with YOLO, and sends the video around each detection to a server:

```
CameraSource ──► RingBuffer ──► ObjectDetectionNode ──► TransportNode ═══► server
(4 s chunks)     (last 8 s)     (YOLO: "person")        (WebSocket)
      ▲               │                  │
      │               └──◄── Detection ──┘
```

1. **[CameraSource](video.md#camerasource)** records in chunks of `chunk_s` seconds (4 by default). Each chunk is a standalone MP4, pushed into the graph as an `InputVideoSegment` as soon as it's complete.
2. **[RingBuffer](video.md#ringbuffer)** stores the chunks while nothing is detected, keeping the last `buffer_s` seconds (8 by default).
3. **[ObjectDetectionNode](detection.md#objectdetectionnode)** looks for `objects` in each chunk (YOLO by default) and publishes a `Detection`.
4. When something is detected, the ring buffer **releases** what it stored (mode `batch`), then the detected chunk and every new one as it arrives (mode `realtime`). It stops after `idle_s` seconds (15 by default) without a detection, and starts storing again.
5. **[TransportNode](transport.md)** sends the released chunks and the end of the stream. The server receives plain `InputVideoSegment`s, and what it sends back (context lines, tool calls, its answer) is printed.

While nothing is detected, nothing leaves the machine. With no objects, every chunk is sent.

## From the command line

```bash
pip install "visiongraph[ws,yolo]"
visiongraph-client ws://server:8765                          # the default camera, looking for people
visiongraph-client ws://server:8765 --objects person,dog --chunk 4 --buffer 8 --idle 15
visiongraph-client ws://server:8765 --source video.mp4       # a file instead, read in real time (--fast: as fast as possible)
visiongraph-client ws://server:8765 --objects ''             # no detection: send every chunk
python -m visiongraph.client ws://server:8765                # the same
```

Ctrl-C (or `--duration S`, or the end of a `--source` file) stops it. It then sends the last chunk and the end of the stream, waits up to `--timeout` seconds for the server's answer, and exits:

```
client   camera (default) -> ws://127.0.0.1:8765, detecting person
client   send     #0 batch 00:00-00:04
client   send     #1 batch 00:04-00:08
client   send     #2 realtime 00:08-00:12
client   detect   #2 person (p=0.99)
server   context  <detection start="00:00" end="00:04" mode="batch">person (p=0.99)</detection>
```

| option | default | |
|---|---|---|
| `--objects` | `person` | comma-separated objects to detect: COCO class names for YOLO (person, car, dog, cat, bicycle, ...). `''` sends everything |
| `--chunk` | 4 | chunk length, seconds |
| `--buffer` | 8 | seconds stored before a detection |
| `--idle` | 15 | stop sending after this many seconds without a detection |
| `--threshold` | 0.5 | detection confidence |
| `--device` | default camera | camera index or name |
| `--source` | | a video file instead of the camera; `--fast` reads it as fast as possible |
| `--fps` | 15 | frames per second recorded |
| `--duration` | until Ctrl-C | seconds to record |
| `--timeout` | 60 | seconds to wait for the server's answer at the end |
| `-v` | | log what the client does (add `TRACE=1` to [trace](tracing.md) every item) |

## As a class

```python
from visiongraph.client import Client

client = Client("ws://server:8765", objects=["person"])
response = client.run()                 # until Ctrl-C; returns the server's Response (or None)

# or drive it yourself
with Client("ws://server:8765", objects=["dog"], chunk_s=2, buffer_s=6) as client:
    time.sleep(60)
```

`Client(url, objects=("person",), detector=None, device=None, source=None, chunk_s=4.0, buffer_s=8.0, idle_s=15.0, threshold=0.5, detect_fps=1.0, nodes=(), send=(), on_receive=None, trace=None, **camera_options)`:

- **`url`**: the server (`ws://host:port`) or a [Transport](transport.md#transports) object.
- **`detector`**: any `Detector`. The default is `YoloDetector()`; use `LayaDetector()` or [your own](detection.md#your-own-detector) instead.
- **`nodes`**: more nodes, added after the detection node, so they see the chunks and the detections.
- **`send`**: more types to send, e.g. `[Detection]` so the server also gets the client's detections.
- **`on_receive(item)`**: called with everything the server sends. By default it is printed.
- **`camera_options`**: go to `CameraSource`, e.g. `fps=10`, `max_width=640`, `realtime=False`, `input_args=[...]`.
- `client.camera`, `client.ring`, `client.detection`, `client.link` and `client.graph` are the parts. `start()` connects and starts recording; `stop(response_timeout)` ends the stream and returns the server's `Response`.

## A server for it

Any graph that starts with a `TransportNode(..., server=True)` and handles `InputVideoSegment`s. For example, this one describes each chunk and plans:

```python
link = TransportNode("ws://0.0.0.0:8765", server=True, send=[ContextUpdate, ToolResponse, Response])
graph = Graph([link, DecodeNode(), DetectionNode(...), LLMNode(...), VisionNode(...)], name="server")
link.ended.wait()     # the client stopped
graph.close()         # the LLMNode answers; its Response goes back to the client
link.close()
```

The [examples](examples.md) have three servers to run it against.
