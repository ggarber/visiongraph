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

- Items pushed from outside (`graph.push(item)`, from any thread) are queued and handled **one at a time** on the graph's own thread.
- `publish` inside a handler calls every subscriber **right away, depth first**, so one segment goes through the whole graph before the next one starts.
- Handlers never run at the same time, so nodes need no locks.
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
InputVideoSegment -> DecodeNode    -> VideoClip
VideoClip         -> DetectionNode -> Detection
Detection         -> LLMNode       (adds the segment's context line) -> ContextUpdate
Detection         -> VisionNode    (only if detected) -> VisionResult
VisionResult      -> LLMNode       (replaces the line with detection + description) -> ContextUpdate
EndOfStream       -> LLMNode       (tool loop on the context) -> ToolRequest, ToolResponse, Response
```
