# Video input

Video gets into a graph in one of two ways:
- **`CameraSource`**: a camera (or a file), recorded with ffmpeg in chunks;
- **`StreamSource`**: bytes that arrive from somewhere else, such as an upload or a stream.

Both push `InputVideoSegment`s. A `RingBuffer` can hold them until something is detected.

## CameraSource

`CameraSource(device=None, source=None, chunk_s=4.0, fps=15, max_width=1280, realtime=True, input_args=None, workdir=None)` is a node that records the **default camera** with ffmpeg. Each **chunk** of `chunk_s` seconds is pushed into the graph as soon as it's complete, as an `InputVideoSegment` with mode `REALTIME`. Every chunk is a standalone MP4 (H.264, no audio) that starts with a keyframe.

```python
camera = CameraSource(chunk_s=4.0)
graph = Graph([camera, DetectionNode(...), ...])
camera.start()        # once the graph is built
...
camera.stop()         # the last, shorter chunk is pushed too
graph.close()
camera.cleanup()      # removes the chunk files still on disk
```

- **Camera input** depends on the platform:
    - **macOS:** avfoundation. `device` is an index or a name; the default is 0. The terminal needs camera access.
    - **Linux:** v4l2. `device` is an index or a `/dev/video*` path; the default is `/dev/video0`.
    - **Windows:** dshow. `device` is the camera's name, and it is required.
- **`source="video.mp4"`** records a file instead. With `realtime=True` (the default) it's read at its own speed, as if from a camera. The source ends by itself: `camera.finished` is set and `camera.wait()` returns.
- **`input_args`** replaces the input with any ffmpeg input, such as `["-i", "rtsp://..."]` or `["-f", "lavfi", "-i", "testsrc"]`.
- **`fps` and `max_width`** limit what is encoded.

## RingBuffer

`RingBuffer(buffer_s=8.0, idle_s=15.0, trigger=True, delete=True)` keeps the last seconds of video and lets it through **only around detections**. This is what a camera does so it doesn't send everything.

- **While idle**, it stores every `InputVideoSegment`, keeping `buffer_s` seconds before the newest one. Older segments drop out, and their files are deleted.
- **On a `Detection` with `detected=True`** (from a detection node later in the graph), it publishes the stored segments as `ReleasedSegment`s, oldest first, with mode **`BATCH`**. Then it publishes the detected segment and every new one as it arrives, with mode **`REALTIME`**.
- **After `idle_s` seconds of video without a detection**, it stops and stores again. With `idle_s=None` it never stops once triggered.
- **`trigger=False`** releases everything as it arrives.

```python
ring = RingBuffer(buffer_s=8, idle_s=15)
graph = Graph([camera, ring, ObjectDetectionNode(["person"]),
               TransportNode("ws://server:8765", send=[ReleasedSegment, EndOfStream])])
```

- **Put it before the detection node**, so it stores a segment before the detection for that segment arrives.
- **Released segments are their own type** (`ReleasedSegment`, wrapping the segment) so a `TransportNode` can send just those. The peer receives a plain `InputVideoSegment`.
- **Files:** with `delete=True`, a released segment's file is deleted when the next segment arrives (it has been sent by then).

This is the chain of the [default client](client.md).

## StreamSource

`StreamSource(graph, buffered_s=None, batch_s=10.0, realtime_s=4.0, min_s=1.0, workdir=None)` turns an incoming video into `InputVideoSegment`s and pushes them into the graph.

- **Fragmented MP4** (a live stream or a chunked upload): `feed(bytes)` as the data arrives. Each window is cut **as soon as it is complete**, written as a small standalone fMP4 (init segment and its fragments), and pushed. `feed` is cheap enough to call on an event loop.
- **Regular mp4**: it can't be cut while it arrives. `close(path)` cuts it by time once complete.
- **`buffered_s`**: how many seconds at the start were recorded earlier (a camera's ring buffer). Fragments before that are `BATCH` and grouped into `batch_s` windows; later ones are `REALTIME` and grouped into shorter `realtime_s` windows. `None` means everything is batch.
- Windows follow the **video's own timestamps** (each fragment's `tfdt`), not when the bytes arrived, and never overlap. A tail shorter than `min_s` is merged into the window before it.

```python
source = StreamSource(graph, buffered_s=5.0)
for chunk in incoming_bytes:
    source.feed(chunk)
source.close("/path/to/the/whole/upload.mp4")
graph.close()
source.cleanup()      # removes the temporary segment files
```

## Decoding: `segment.decode()`

`clip = await segment.decode(fps=2.0, max_count=32, max_px=512)` turns an `InputVideoSegment` into evenly spaced frames (a `VideoClip`). It's a coroutine: call it from an `async def` handler (or `asyncio.run(...)` outside a graph).

- **ffmpeg runs in a worker thread** (`asyncio.to_thread`). The graph still waits for it before the next subscriber or item: decoding never overlaps other work in the graph.
- **Decoded once per set of options.** The clip is kept on the segment: every node that asks for the same `fps`, `max_count` and `max_px` gets the same `VideoClip`, and callers awaiting it at the same time share one decode. A failure (`DecodeError`, a `ValueError`) is kept too and raised to every caller; in a graph it becomes an `Error`.
- **Long segments get fewer frames per second**, so a clip never exceeds `max_count`. The longest edge is at most `max_px`.
- **Timings:** each decode records `queued_s` (from when the segment was complete to the start of the decode) and `decode_s` in the segment's `timings`, and fills in `end_s` if it wasn't known.
- **Files are left in place.** Whoever created a segment removes its file: `StreamSource.cleanup()`, `CameraSource.cleanup()`, or a `TransportNode`'s `close()` for segments received from a peer. (A `RingBuffer` deletes the segments that drop out of its buffer.)
- **Memory:** the clip lives as long as the segment does.

The `DetectionNode` decodes each segment this way and publishes the `VideoClip` before its `Detection`, so nodes that want frames can subscribe to `VideoClip` or read `detection.clip`.

Helpers in `visiongraph.video`: `extract(path, ...)` to decode a file, `pick(clip, n)` for `n` evenly spaced frames, `duration(path)`.
