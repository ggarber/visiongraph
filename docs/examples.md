# Examples

The examples are in [`examples/`](https://github.com/ggarber/claudecam/tree/main/visiongraph/examples), one folder each. Each folder has a **`server.py`** that runs the agent's analysis and a **`client.py`** that records the camera, or a file with `--source video.mp4`, and sends it over a WebSocket. Start the server first:

```bash
pip install "visiongraph[ws]"
python examples/<name>/server.py                    # listens on ws://0.0.0.0:8765 (--port to change)
python examples/<name>/client.py                    # the default camera; --url ws://SERVER:8765, --source video.mp4
```

The client runs until Ctrl-C, `--duration S`, or the end of its `--source` file. It then sends the end of the stream and prints what the server sent back. Add `TRACE=1` to either side to [trace](tracing.md) what flows through it.

| example | client | server |
|---|---|---|
| `print_detections` | sends every chunk | its own detector and node, no model |
| `alert_on_person` | the [default client](client.md): YOLO, then the video around each person | Laya + Qwen: detect, describe, alert |
| `distributed` | detects, and sends only the detections | plans with the detections in its context |

## print_detections

A detector and a node of your own, with no model or GPU needed. The **client** is the [default client](client.md) without detection, so it sends every 4 s chunk. The **server** decodes each chunk, checks whether the picture is mostly bright, and sends back one context line per chunk:

```bash
python examples/print_detections/server.py
python examples/print_detections/client.py --source video.mp4
```

```
server   context  [00:00-00:04 realtime] bright (p=0.56)
server   context  [00:04-00:08 realtime] nothing detected (p=0.42)
```

## alert_on_person

The full loop, split between a camera and a GPU server:

1. The **client** is the [default client](client.md). It runs YOLO on each 4 s chunk. When a person appears, it sends the 8 s before the person appeared, then the live video until no one has been seen for 15 s.
2. The **server** checks each chunk for a person with Laya, and describes what they do with Qwen.
3. When the client stops, the server's Qwen decides whether to call a `send_alert` tool, which a `Notifier` throttles. The context lines, tool calls and answer go back to the client.

```bash
pip install "visiongraph[ws,laya,qwen]"     # on the server; downloads the models once
python examples/alert_on_person/server.py
pip install "visiongraph[ws,yolo]"          # on the client
python examples/alert_on_person/client.py   # same as: visiongraph-client ws://127.0.0.1:8765 --objects person
```

Use `QWEN_MODEL_ID=Qwen/Qwen3.5-0.8B` on a small server.

## distributed

One agent on two machines, connected by a [TransportNode](transport.md). This time the video stays on the camera:

- **Client** (e.g. a camera): a `CameraSource` followed by an `ObjectDetectionNode`. It sends only the `Detection`s.
- **Server:** an `LLMNode` that plans with the client's detections in its context. Its tool results and answer come back to the client.

```bash
python examples/distributed/server.py
python examples/distributed/client.py --source video.mp4
```

```
client  detected   2 movement (p=1.00)
server  context    [00:08-00:12 realtime] movement (p=1.00)
server  tool       send_alert {'message': 'Seen: [00:08-00:12 realtime] movement (p=1.00)'}
server  response   Alerted the owner.
```

No model is needed by default:
- **Detection:** a motion detector. `--detector yolo --objects person` uses YOLO on the client instead.
- **Planning:** a rule-based stand-in for the LLM. `--llm qwen` uses Qwen3.5 on the server instead.
