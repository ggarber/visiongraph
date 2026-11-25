# Transport: one agent on two machines

A `TransportNode` connects a graph to a graph in **another process**, so the steps of one agent can run where they fit best. For example, a camera decodes the video and detects objects, and a server describes the clips and plans with an LLM.

```
client (camera)                                        server
StreamSource ► DecodeNode ► DetectionNode ► Transport ═══ Transport ► LLMNode (context, tool loop)
                                              ▲                │
                                              └── ContextUpdate, ToolResponse, Response ◄┘
```

## One node, both sides

The same node is used on both ends. `server=True` only means it listens for the peer instead of connecting to it:

```python
from visiongraph.transport import TransportNode

# client: send detections and the end of the stream
link = TransportNode("ws://server:8765", send=[Detection, EndOfStream])

# server: send the results back
link = TransportNode("ws://0.0.0.0:8765", server=True, send=[ContextUpdate, ToolResponse, Response])
```

- **Sending:** data of the types in `send` that is published in the graph is sent to the peer.
- **Receiving:** data the peer sends is **pushed into the graph**, so local nodes handle it like their own. A server's `LLMNode` gets the client's `Detection`s and adds them to its context. Received items are **never sent back**, so both sides can forward the same types without echoing.
- **`EndOfStream`:** the peer's isn't pushed, because it would end the graph's stream twice. It sets `link.ended`, and the receiving side closes its graph when it wants to: `graph.close()` then publishes its own `EndOfStream`, so its `LLMNode` answers once.
- **`link.wait(Response, timeout)`** returns the first item of that type received from the peer, even after the local graph has closed. `link.received(Type)` lists everything received so far.
- **`on_receive=callback`** is called with everything received, on the transport's thread, e.g. to print the server's answers on a client.
- **`link.wait_connected(timeout)`** waits for the peer, and `link.close()` sends what is queued, then disconnects.

## Media travels too

Every built-in data type has a codec (`visiongraph/transport/codec.py`):

| type | sent as |
|---|---|
| `InputVideoSegment` | its metadata **and its video file** (base64). A segment cut by time out of a regular mp4 is re-encoded to just its part. The receiver writes it to a temporary file |
| `VideoClip` | its frames as JPEG (base64), with their times |
| `Detection`, `VisionResult`, `ContextUpdate`, `Error` | their fields, and the segment's metadata (not its media) |
| `ToolRequest`, `ToolResponse`, `Response`, `EndOfStream` | their fields |

So the split can happen anywhere in the graph:
- send segments, and the server does everything;
- send clips, and the server skips decoding;
- send detections, and the camera keeps the video.

Your own data types travel once registered:

```python
from visiongraph.transport import register, send_as

register(MyEvent)                                   # a dataclass with JSON-friendly fields
register(MyFrame, encode=lambda f: {...}, decode=lambda data, ctx: MyFrame(...))
send_as(MyWrapper, lambda w: w.segment)              # sent as another registered type
```

`ReleasedSegment` (from a [RingBuffer](video.md#ringbuffer)) is sent that way: the peer receives its `InputVideoSegment`.

## Transports

| URL | transport |
|---|---|
| `ws://host:port`, `wss://…` | `WebSocketTransport` (`pip install "visiongraph[ws]"`): JSON messages over one WebSocket; the server talks to the first client that connects |
| — | `memory_pair()`: two ends in one process, for tests |

The node takes a URL or a `Transport` object. Other transports, such as WebRTC data channels or MQTT, implement the same four methods (`start`, `send`, `wait_connected`, `close`) and are picked by URL scheme in `open_transport`.

## Examples

- [The default client](client.md): a camera that sends the video around each detection, from the command line or as a class.
- [`examples/`](examples.md): a `client.py` and a `server.py` for each example. In `distributed/`, the client detects objects and the server plans with them in its context.
