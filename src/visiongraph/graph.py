"""Nodes and the graph that connects them over pub/sub.

A node subscribes to data types and publishes data objects. The graph has one dispatch thread:
everything pushed into it from outside is queued and handled there, one item at a time.
`publish` from inside a handler calls every subscriber of that type right away, in the order the
nodes were added to the graph, before returning. So one input item runs through the whole graph
(depth first) before the next starts, handlers never run concurrently, and nodes need no locks.

Because of that order, put observers and nodes that must see an item first earlier in the list:
e.g. a node that records a detection before a slower node describes it.

A handler that raises doesn't stop the graph: an `Error` is published instead.
"""

import logging
import queue
import threading

from .data import EndOfStream, Error, InputVideoSegment

log = logging.getLogger(__name__)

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
        self.graph.publish(data)


def _segment_of(data):
    if isinstance(data, InputVideoSegment):
        return data
    return getattr(data, "segment", None)


class Graph:
    def __init__(self, nodes, name="graph"):
        self.name = name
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

    def push(self, data):
        """Hands an item to the graph from any thread; it's handled on the graph's thread."""
        self._queue.put(data)

    def publish(self, data):
        if threading.current_thread() is not self._thread:
            self.push(data)
            return
        for data_type, handler, node in list(self._subs):
            if not isinstance(data, data_type):
                continue
            try:
                handler(data)
            except Exception as e:
                name = node.name if node else getattr(handler, "__qualname__", "handler")
                log.exception("[%s] %s failed on %s", self.name, name, type(data).__name__)
                if not isinstance(data, Error):
                    self.publish(Error(name, data, e, _segment_of(data)))

    def _run(self):
        while True:
            data = self._queue.get()
            if data is _STOP:
                return
            if not self._cancelled:
                self.publish(data)

    def close(self, timeout=None):
        """Sends EndOfStream and waits until everything pushed so far has been handled."""
        self.push(EndOfStream())
        self._queue.put(_STOP)
        self._thread.join(timeout)

    def cancel(self):
        """Drops the items still queued (the one being handled can't be interrupted)."""
        self._cancelled = True
        self._queue.put(_STOP)
