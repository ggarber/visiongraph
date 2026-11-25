# Video input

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

## DecodeNode

`DecodeNode(fps=2.0, max_count=32, max_px=512)` decodes each segment **once** with ffmpeg into evenly spaced frames (a `VideoClip`) that every later model shares. Long segments get fewer frames per second so a clip never exceeds `max_count`. It records `decode_s` and `queued_s` in the segment's `timings`.

Helpers in `visiongraph.video`: `extract(path, ...)` to decode a file, `pick(clip, n)` for `n` evenly spaced frames, `duration(path)`.
