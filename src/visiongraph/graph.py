"""Nodes and the graph that connects them over pub/sub.

A node subscribes to data types and publishes data objects. The graph has one dispatch thread:
everything pushed into it from outside is queued and handled there, one item at a time.
`publish` from inside a handler calls every subscriber of that type right away, in the order the
nodes were added to the graph, before returning. So one input item runs through the whole graph
(depth first) before the next starts, handlers never run concurrently, and nodes need no locks.

Because of that order, put observers and nodes that must see an item first earlier in the list:
e.g. a node that records a detection before a slower node describes it.

A handler that raises doesn't stop the graph: an `Error` is published instead.

Tracing: with the TRACE environment variable set (1, true or yes; VISIONGRAPH_TRACE works too), or
Graph(trace=True), every item published or pushed is logged with who produced it, and every node
that handles it is logged with how long it took. Logger "visiongraph.trace", level INFO.
"""

import logging
import os
import queue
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


class Node:
    """Subclasses subscribe in `setup()` with `self.subscribe(Type, handler)`."""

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
        self.graph.publish(data, source=self)


def _segment_of(data):
    if isinstance(data, InputVideoSegment):
        return data
    return getattr(data, "segment", None)


class Graph:
    def __init__(self, nodes, name="graph", trace=None):
        self.name = name
        self.trace = trace_enabled() if trace is None else trace
        if self.trace:
            _ensure_trace_output()
        self.nodes = list(nodes)
        self._subs = []  # (type, handler, node), in subscription order
        self._queue = queue.Queue()
        self._cancelled = False
        for node in self.nodes:
            node.attach(self)
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def subscribe(self, data_type, handler, node=None):
        self._subs.append((data_type, handler, node))

    def push(self, data, source=None):
        """Hands an item to the graph from any thread; it's handled on the graph's thread."""
        if self.trace:
            trace_log.info("[%s] push %s (from %s)", self.name, describe(data),
                           source.name if isinstance(source, Node) else source or "outside")
        self._queue.put(data)

    def publish(self, data, source=None):
        if threading.current_thread() is not self._thread:
            self.push(data, source)
            return
        if self.trace:
            trace_log.info("[%s] publish %s (by %s)", self.name, describe(data),
                           source.name if isinstance(source, Node) else source or "the graph")
        for data_type, handler, node in list(self._subs):
            if not isinstance(data, data_type):
                continue
            name = node.name if node else getattr(handler, "__qualname__", "handler")
            started = time.monotonic()
            try:
                handler(data)
            except Exception as e:
                if self.trace:
                    trace_log.info("[%s]   %s failed on %s after %.1f ms: %s", self.name, name, type(data).__name__,
                                   (time.monotonic() - started) * 1000, e)
                log.exception("[%s] %s failed on %s", self.name, name, type(data).__name__)
                if not isinstance(data, Error):
                    self.publish(Error(name, data, e, _segment_of(data)))
            else:
                if self.trace:
                    trace_log.info("[%s]   %s handled %s (%.1f ms)", self.name, name, type(data).__name__,
                                   (time.monotonic() - started) * 1000)

    def _run(self):
        while True:
            data = self._queue.get()
            if data is _STOP:
                return
            if not self._cancelled:
                self.publish(data, source="queue")

    def close(self, timeout=None):
        """Sends EndOfStream and waits until everything pushed so far has been handled."""
        self.push(EndOfStream())
        self._queue.put(_STOP)
        self._thread.join(timeout)

    def cancel(self):
        """Drops the items still queued (the one being handled can't be interrupted)."""
        self._cancelled = True
        self._queue.put(_STOP)
