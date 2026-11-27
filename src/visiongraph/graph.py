"""Nodes and the graph that connects them over pub/sub.

A node subscribes to data types and publishes data objects. The graph has one dispatch thread,
which runs an asyncio event loop: everything pushed into it from outside is queued and handled
there, one item at a time, in order. The next queued item only starts once every handler of the
current one (and everything they published) has finished, so handlers never run concurrently and
nodes need no locks.

Handlers can be plain functions or `async def` coroutines; the graph awaits coroutines. Either
way, the subscribers of an item run one after the other, in the order the nodes were added (the
order of the `subscribe` calls), depth first.

`publish(item)` from inside a handler returns an awaitable. The ordering guarantees:

- `await self.publish(item)` (in an async handler) dispatches `item` to all its subscribers right
  then: the await returns once they have all finished.
- Not awaited (a sync handler, or fire-and-forget), `item` is dispatched as soon as the handler
  returns (a coroutine: once it has finished), before the next subscriber of the item that
  handler was given, and before the handler is reported as done.
- The items one handler publishes are always dispatched in the order it published them: awaiting
  one first dispatches the earlier ones it didn't await.
- A handler that raises still gets what it published dispatched; then the `Error`.

So a sync handler that publishes once, at its end, behaves exactly as a direct call would. One
that publishes and then keeps working (e.g. a loop that publishes as it goes) has its items
delivered after it returns: make it `async def` and await `publish` if subscribers must see them
right away (the LLMNode's tool loop does).

`publish` from another thread, or on the loop outside a handler (e.g. from a task a handler
started that outlives it), queues the item like `push`.

Because of that order, put observers and nodes that must see an item first earlier in the list:
e.g. a node that records a detection before a slower node describes it.

Blocking work (ffmpeg, model inference) can run synchronously inside handlers: nothing else runs
on the graph's loop. A handler may also await `asyncio.to_thread(...)`; the graph still waits
for it before moving on (`InputVideoSegment.decode` does this).

A handler that raises doesn't stop the graph: an `Error` is published instead.

Tracing: with the TRACE environment variable set (1, true or yes; VISIONGRAPH_TRACE works too), or
Graph(trace=True), every item published or pushed is logged with who produced it, and every node
that handles it is logged with how long it took (for a coroutine, until it finished; in both
cases including the items it published). Logger "visiongraph.trace", level INFO.
"""

import asyncio
import contextvars
import inspect
import logging
import os
import threading
import time

from .data import EndOfStream, Error, InputVideoSegment

log = logging.getLogger(__name__)
trace_log = logging.getLogger("visiongraph.trace")


def trace_enabled():
    """TRACE (or VISIONGRAPH_TRACE) is set to 1, true or yes."""
    value = os.environ.get("TRACE") or os.environ.get("VISIONGRAPH_TRACE") or ""
    return value.strip().lower() in ("1", "true", "yes", "on")


def _ensure_trace_output():
    """Tracing must show even when the app configured no logging."""
    if not logging.getLogger().handlers and not trace_log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
        trace_log.addHandler(handler)
        trace_log.propagate = False
    trace_log.setLevel(logging.INFO)


def describe(data):
    """A short one-line description of a data item, for traces."""
    kind = type(data).__name__
    seg = _segment_of(data)
    parts = ["#%d" % seg.index] if seg is not None else []
    for attr in ("name", "label", "line", "text"):
        value = getattr(data, attr, None)
        if isinstance(value, str) and value:
            parts.append("%s=%r" % (attr, value[:80]))
            break
    short = getattr(data, "short", None)
    if callable(short):
        try:
            parts.append(short())
        except Exception:
            pass
    return "%s%s" % (kind, (" " + " ".join(parts)) if parts else "")


_STOP = object()

# The handler call running right now on a graph's loop (a _Frame), so publish() knows where it is.
_current = contextvars.ContextVar("visiongraph_handler", default=None)


class _Frame:
    """One handler call: what it published and hasn't been dispatched yet, in order."""

    def __init__(self, graph):
        self.graph = graph
        self.pending = []
        self.closed = False

    async def flush(self, upto=None):
        """Dispatches the pending items in order, up to and including `upto` (None: all)."""
        while self.pending:
            p = self.pending.pop(0)
            await p._dispatch()
            if p is upto:
                return


class _Publish:
    """What publish() returns inside a handler. Awaiting it dispatches the item right away (the
    handler's earlier un-awaited items first); left alone, it's dispatched when the handler returns."""

    def __init__(self, graph, data, source, frame):
        self.graph, self.data, self.source, self.frame = graph, data, source, frame
        self.done = False

    async def _dispatch(self):
        if not self.done:
            self.done = True
            await self.graph._dispatch(self.data, self.source)

    async def _await(self):
        if self.done:
            return
        if self in self.frame.pending:
            await self.frame.flush(upto=self)
        else:
            await self._dispatch()

    def __await__(self):
        return self._await().__await__()


class _Queued:
    """publish() outside a handler: the item was queued; there's nothing to wait for."""

    def __await__(self):
        return iter(())


_QUEUED = _Queued()


class Node:
    """Subclasses subscribe in `setup()` with `self.subscribe(Type, handler)`. A handler is a plain
    function or an `async def` coroutine function."""

    name = None

    def attach(self, graph):
        self.graph = graph
        self.name = self.name or type(self).__name__
        self.setup()

    def setup(self):
        pass

    def subscribe(self, data_type, handler):
        self.graph.subscribe(data_type, handler, self)

    def publish(self, data):
        """Publishes `data` and returns an awaitable: see Graph.publish."""
        return self.graph.publish(data, source=self)


def _segment_of(data):
    if isinstance(data, InputVideoSegment):
        return data
    return getattr(data, "segment", None)


def _who(source, default):
    return source.name if isinstance(source, Node) else source or default


class Graph:
    def __init__(self, nodes, name="graph", trace=None):
        self.name = name
        self.trace = trace_enabled() if trace is None else trace
        if self.trace:
            _ensure_trace_output()
        self.nodes = list(nodes)
        self._subs = []  # (type, handler, node), in subscription order
        self._loop = asyncio.new_event_loop()
        self._queue = asyncio.Queue()
        self._cancelled = False
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        for node in self.nodes:
            node.attach(self)
        self._thread.start()

    def subscribe(self, data_type, handler, node=None):
        """`handler(item)` is a function or a coroutine function."""
        self._subs.append((data_type, handler, node))

    def push(self, data, source=None):
        """Hands an item to the graph from any thread. It's handled on the graph's thread, after
        everything queued before it."""
        if self.trace:
            trace_log.info("[%s] push %s (from %s)", self.name, describe(data), _who(source, "outside"))
        self._enqueue(data)

    def _enqueue(self, data):
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, data)
        except RuntimeError:  # the loop is closed: the graph has stopped
            log.debug("[%s] %s pushed after the graph stopped: dropped", self.name, type(data).__name__)

    def publish(self, data, source=None):
        """From a handler of this graph: returns an awaitable. Awaiting it dispatches `data` to its
        subscribers right away; if it isn't awaited, `data` is dispatched once the handler returns
        (see the module docstring for the exact order). Anywhere else, `data` is queued like push()."""
        frame = _current.get() if threading.current_thread() is self._thread else None
        if frame is None or frame.graph is not self or frame.closed:
            self.push(data, source)
            return _QUEUED
        p = _Publish(self, data, source, frame)
        frame.pending.append(p)
        return p

    async def _dispatch(self, data, source):
        """Calls every subscriber of `data`, one after the other, in subscription order."""
        if self.trace:
            trace_log.info("[%s] publish %s (by %s)", self.name, describe(data), _who(source, "the graph"))
        for data_type, handler, node in list(self._subs):
            if not isinstance(data, data_type):
                continue
            name = node.name if node else getattr(handler, "__qualname__", "handler")
            started = time.monotonic()
            frame = _Frame(self)
            token = _current.set(frame)
            error = None
            try:
                result = handler(data)
                if inspect.isawaitable(result):
                    await result
            except Exception as e:
                error = e
            finally:
                _current.reset(token)
            frame.closed = True
            await frame.flush()  # what the handler published and didn't await, in order
            if error is not None:
                if self.trace:
                    trace_log.info("[%s]   %s failed on %s after %.1f ms: %s", self.name, name, type(data).__name__,
                                   (time.monotonic() - started) * 1000, error)
                log.error("[%s] %s failed on %s", self.name, name, type(data).__name__, exc_info=error)
                if not isinstance(data, Error):
                    await self._dispatch(Error(name, data, error, _segment_of(data)), None)
            elif self.trace:
                trace_log.info("[%s]   %s handled %s (%.1f ms)", self.name, name, type(data).__name__,
                               (time.monotonic() - started) * 1000)

    async def _main(self):
        while True:
            data = await self._queue.get()
            if data is _STOP:
                return
            if not self._cancelled:
                await self._dispatch(data, "queue")

    def _run(self):
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        finally:
            try:
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
                self._loop.run_until_complete(self._loop.shutdown_default_executor())
            finally:
                self._loop.close()

    def close(self, timeout=None):
        """Sends EndOfStream and waits until everything pushed so far has been handled."""
        self.push(EndOfStream())
        self._stop()
        self._thread.join(timeout)

    def cancel(self):
        """Drops the items still queued (the one being handled can't be interrupted)."""
        self._cancelled = True
        self._stop()

    def _stop(self):
        if not self._stopped:
            self._stopped = True
            self._enqueue(_STOP)
