# Concepts

## Graph and nodes

A `Graph` holds a list of `Node`s. A node **subscribes** to event types and **publishes** events ([`Event`s](data.md#event), which record their `source`). It doesn't know who consumes what it publishes, so nodes can be added, removed or swapped without touching the others. A node never receives the events it published itself.

```python
from visiongraph import Graph, Node, DetectionResult

class LogDetections(Node):
    def setup(self):                      # called when the node is added to a graph
        self.subscribe(DetectionResult, self.on_detection)

    def on_detection(self, d):
        print(d.summary())

graph = Graph([..., LogDetections()])
graph.subscribe(DetectionResult, print)          # plain functions can subscribe too
```

## One dispatch thread per graph

- Each graph has one thread, which runs an **asyncio event loop**. Items pushed from outside (`graph.push(item)`, from any thread) are queued and handled **one at a time**, in order, on that thread. The next item starts only once every handler of the current one, and everything they published, has finished.
- Handlers are **plain functions or `async def` coroutines**. The graph awaits coroutines; either way an item's subscribers run one after the other, so one segment goes through the whole graph before the next one starts.
- Handlers never run at the same time, so nodes need no locks.
- Blocking work (ffmpeg, a model) can stay synchronous inside a handler: nothing else runs on the loop. A handler can also await `asyncio.to_thread(...)` (as `segment.decode()` does); the graph still waits for it.

### Publishing

- `publish` inside a handler returns an awaitable. In an `async def` handler, **`await self.publish(item)`** dispatches the item to all its subscribers right then, depth first, and returns once they have finished.
- **Not awaited** (a plain handler, or fire-and-forget), the item is dispatched as soon as the handler returns (an async one: once it has finished), before the next subscriber of the item that handler was given. A plain handler that publishes once, at its end, behaves exactly like a direct call.
- The items one handler publishes are dispatched **in the order it published them**: awaiting one first dispatches the earlier ones it didn't await. If the handler raises, what it published is still dispatched, then the `Error`.
- A handler that publishes and then keeps working (e.g. a loop that publishes as it goes, like the `AgentNode`'s tool loop) should be `async def` and await `publish`, so subscribers see each item right away.
- `publish` from another thread (or from a task that outlives its handler) is queued like `push`.

```python
class Describe(Node):
    def setup(self):
        self.subscribe(DetectionResult, self.on_detection)

    async def on_detection(self, d):
        clip = await d.segment.decode()          # shared with every node that asks for the same options
        await self.publish(VisionResult(describe(clip), d.segment, d))
```

## Lifecycle

**`Begin` → items → `End` → `close()`.**

- **`Begin`**: the graph publishes it once, right before the first item it handles (so subscribers added after `Graph(...)` still see it), so nodes can set up per stream. It carries the graph's name and the start time (`graph`, `started_at`).
- **Items**: whatever is pushed (segments from a source, data from a peer) and published.
- **`End`**: `graph.end()` publishes it once, after everything queued before it, and waits until it and everything before it has been handled. The `AgentNode` answers, a `RingBuffer` lets go of its files, a node of your own finishes. The graph keeps running: items pushed after `end()` (e.g. a server's answer arriving over a [TransportNode](transport.md)) are still handled.
- **`close()`**: ends the stream if `end()` wasn't called, waits, then **releases** the graph: the `on_close` callbacks (e.g. a `StreamSource`'s folder), then every node's `close()`, in **reverse node order**. A failing `close()` is logged and the others still run. Afterwards nothing the graph created is left on disk. Calling it again does nothing; items pushed after it are dropped.
- **`cancel()`**: drops what is still queued (the item being handled finishes; `End` isn't published), then releases the graph like `close()`. It returns at once unless `cancel(wait=True)`.

Only the graph publishes `Begin` and `End`: pushing or publishing one raises `TypeError`. A node that holds resources (a process, a connection, temporary files) overrides `close()`. It runs on the graph's thread after the last item, and must not publish; results the app reads after `close()` (stats, the context) stay.

```python
class Recorder(Node):
    def setup(self):
        self.subscribe(Begin, lambda b: print("stream", b.graph, "started"))
        self.subscribe(MediaSegment, self.on_segment)
        self.subscribe(End, lambda e: print("done"))

    def close(self):
        shutil.rmtree(self.workdir, ignore_errors=True)
```

## Order matters

Subscribers are called **in the order the nodes were added**. Put nodes that must see an item first earlier in the list. For example, a node that reports a detection goes before the `VisionNode` that spends seconds describing it.

## Errors don't stop the graph

If a handler raises, the graph publishes an `Error` (node name, the data it was handling, the exception, and the segment if there is one) and keeps going. The item's other subscribers still get it. The `AgentNode` turns errors into context lines ("could not decode this segment"). An exception in a node's `close()` is only logged: the graph has stopped by then.

## Tracing

`TRACE=1` logs every item published or pushed and every node that handles it: see [Tracing](tracing.md).

## Across machines

A [TransportNode](transport.md) forwards data, media included, to a graph in another process, so an agent's nodes can be split between a camera and a server.

## Data flow

```
Begin          (from the graph, first)
MediaSegment   -> DetectionNode -> VideoClip (await segment.decode()), then DetectionResult (with .clip)
DetectionResult      -> AgentNode     (adds the segment's <detection> line) -> ContextUpdate
DetectionResult      -> VisionNode    (only if detected; model.describe) -> VisionResult
VisionResult   -> AgentNode     (adds the <perception> line) -> ContextUpdate
End            -> AgentNode     (from graph.end() / close(); tool loop with model.chat) -> ToolRequest, ToolResponse, AgentResult
close()        -> every node's close(), in reverse order
```
