# Concepts

## Graph and nodes

A `Graph` holds a list of `Node`s. A node **subscribes** to data types and **publishes** data objects. It doesn't know who consumes what it publishes, so nodes can be added, removed or swapped without touching the others.

```python
from visiongraph import Graph, Node, Detection

class LogDetections(Node):
    def setup(self):                      # called when the node is added to a graph
        self.subscribe(Detection, self.on_detection)

    def on_detection(self, d):
        print(d.summary())

graph = Graph([..., LogDetections()])
graph.subscribe(Detection, print)          # plain functions can subscribe too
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
- A handler that publishes and then keeps working (e.g. a loop that publishes as it goes, like the `LLMNode`'s tool loop) should be `async def` and await `publish`, so subscribers see each item right away.
- `publish` from another thread (or from a task that outlives its handler) is queued like `push`.

```python
class Describe(Node):
    def setup(self):
        self.subscribe(Detection, self.on_detection)

    async def on_detection(self, d):
        clip = await d.segment.decode()          # shared with every node that asks for the same options
        await self.publish(VisionResult(describe(clip), d.segment, d))
```
- `graph.close()` pushes an `EndOfStream` and waits until everything queued so far has been handled. `graph.cancel()` drops what is still queued.

## Order matters

Subscribers are called **in the order the nodes were added**. Put nodes that must see an item first earlier in the list. For example, a node that reports a detection goes before the `VisionNode` that spends seconds describing it.

## Errors don't stop the graph

If a handler raises, the graph publishes an `Error` (node name, the data it was handling, the exception, and the segment if there is one) and keeps going. The item's other subscribers still get it. The `LLMNode` turns errors into context lines ("could not decode this segment").

## Tracing

`TRACE=1` logs every item published or pushed and every node that handles it: see [Tracing](tracing.md).

## Across machines

A [TransportNode](transport.md) forwards data, media included, to a graph in another process, so an agent's steps can be split between a camera and a server.

## Data flow

```
InputVideoSegment -> DetectionNode -> VideoClip (await segment.decode()), then Detection (with .clip)
Detection         -> LLMNode       (adds the segment's context line) -> ContextUpdate
Detection         -> VisionNode    (only if detected) -> VisionResult
VisionResult      -> LLMNode       (replaces the line with detection + description) -> ContextUpdate
EndOfStream       -> LLMNode       (tool loop on the context) -> ToolRequest, ToolResponse, Response
```
