# Detection

The detection nodes decide, for every segment, which of a set of labels appear in it. It's the cheap filter that runs on everything. The deciding is done by a `Detector`:

| detector | runs | install | good for |
|---|---|---|---|
| [`LayaDetector`](#layadetector) | locally (GPU, Apple Silicon or CPU) | `visiongraph` | open-ended labels described in words |
| [`YoloDetector`](#yolodetector) | locally, on a CPU or a Raspberry Pi | `visiongraph` | the 80 COCO classes (person, car, dog, ...), with boxes |
| [`OpenAIDetector`](#openaidetector) | the OpenAI API (or a compatible server) | `visiongraph` | open-ended labels, no GPU |
| [your own](#your-own-detector) | anywhere | | anything else |

## Loading

Detector constructors load nothing. A detector with a model loads it in **`prepare()`**: the detection nodes call it when their graph is built (`Graph(..., prepare=True)`, the default; see [Preparing the models](concepts.md#preparing-the-models)), and the first `detect` does it if nothing did before. It's idempotent and thread-safe, so a detector shared by two nodes is loaded once. `YoloDetector` downloads its model then (once), `LayaDetector` loads Laya, `OpenAIDetector` has nothing to load.

## Query

`Query(criteria, targets, threshold=0.8, instructions=...)`:

- `criteria`: `{label: description}`, including a `"nothing"` label;
- `targets`: the labels that count;
- a clip is `detected` when P(any target) ≥ `threshold`.

## DetectionNode

`DetectionNode(detector, query, fps=2.0, max_count=32, max_px=512)` handles every `MediaSegment`: it decodes it (`await segment.decode(fps, max_count, max_px)`, shared with any node asking for the same options) and publishes the `VideoClip`, then runs the detector and publishes the `DetectionResult`, with `.clip` set so a `VisionNode` can describe the same frames. Timings: `queued_s`, `decode_s`, `detect_s`. A segment that can't be decoded becomes an `Error`.

## ObjectDetectionNode

`ObjectDetectionNode(objects, detector=None, threshold=0.5, fps=1.0, max_px=640, max_count=32)` answers one question per segment: is any of `objects` in it? It publishes a `DetectionResult` for every `MediaSegment`.

```python
ObjectDetectionNode(["person", "dog"])                      # YOLO
ObjectDetectionNode("person", LayaDetector())                # any Detector
ObjectDetectionNode("person", OpenAIDetector())
ObjectDetectionNode(["movement"], MotionDetector(), threshold=0.3)
```

- **It decodes a few frames** (`await segment.decode(fps, max_count, max_px)`), so it works right after a `MediaSource` or a `RingBuffer` on a camera, and right after a `TransportNode` on a server.
- **The same node runs on either side.** On the client it decides what to send; on the server it detects in what arrives.
- **`detector`** is `YoloDetector()` by default, or any `Detector`. A segment is `detected` when P(any object) ≥ `threshold`.

`DetectionNode` is the other way in: it also publishes the `VideoClip`, and runs any `Detector` on the agent's own `Query`.

## YoloDetector

`YoloDetector(cfg=None, weights=None, names=None, input_size=416, min_confidence=0.25, nms=0.4)` runs YOLO with **OpenCV's DNN module**: no PyTorch, so it runs on a CPU or a Raspberry Pi (`pip install visiongraph`).

- **The default model** is YOLOv4-tiny trained on the 80 **COCO** classes: person, bicycle, car, dog, cat, bird, and so on. It is downloaded once, by `prepare()` (when the graph is built) or the first `detect`, into `~/.cache/visiongraph/yolo`; `VISIONGRAPH_CACHE` changes the folder. `detector.labels` lists the classes.
- **Probabilities:** P(label) is the highest confidence of that label in any frame. P("nothing") is 1 minus the highest target's.
- **Boxes:** `answers["boxes"]` lists every target box as `{label, confidence, box: [x, y, w, h], time}`.
- **Any Darknet YOLO model** works: pass its `cfg`, `weights` and class `names`, as paths or URLs.
- Asking for a class the model doesn't know raises an error that lists the ones it knows.

## LayaDetector

`LayaDetector(vegaml=True, device="", frames=9, cell_px=512)` runs [Laya](https://pypi.org/project/laya/) in-process (`pip install visiongraph`).

- `LayaDetector()` loads nothing; `prepare()` (when the graph is built) or the first `detect` loads Laya onto the device.
- It tiles evenly spaced frames into **one contact sheet** and asks a `choice` question. Laya's own `predict(video=...)` answers from the speech transcript when a clip has speech, which would answer "is a person visible?" from audio.
- On the multimodal reader, yes/no questions returned ~1.0 for every clip, so it uses `choice` questions.

## OpenAIDetector

`OpenAIDetector(model="gpt-4.1-mini", api_key=None, base_url=None, frames=9, cell_px=384, detail="auto", timeout_s=60, system_prompt=..., max_new_tokens=200)` asks an OpenAI vision model the same question Laya gets (`pip install visiongraph`).

- **What it sends:** `frames` evenly spaced frames tiled into **one contact sheet** of `cell_px` cells (like Laya), as one image, with the query's `instructions` and each label with its description (`criteria`). The system prompt says the frames are in time order and asks for a probability per option.
- **What it asks for:** JSON with a probability for every label, enforced with a strict JSON schema (`response_format`): `{"person": 0.8, "nothing": 0.2}`.
- **What it returns:** a `DetectionResult` like `LayaDetector`'s, with its `segment`: `label_probabilities` (clamped to 0-1 and normalized to sum to 1; a missing label is 0), `targets`, and `detected` when P(any target) ≥ the query's `threshold`. `answers` has the probabilities under `"subject"`, the model and the token stats.
- **Credentials:** as for [`OpenAIModel`](models.md#credentials): `api_key` and `base_url` win, then `OPENAI_API_KEY` and `OPENAI_BASE_URL`. Or pass an `OpenAIModel` as `model` to share its credentials and settings: `OpenAIDetector(OpenAIModel("gpt-4.1"))`.
- A server behind `base_url` must support `response_format` with a JSON schema.

## Your own detector

Subclass `Detector` and implement `detect(clip, query)`. It gets a `VideoClip` (frames and their times) and the `Query`, and returns a `DetectionResult`:

- give every label you were asked about a probability in `label_probabilities` (the `criteria`, or at least the `targets`);
- set `detected` to P(any target) ≥ `query.threshold`, and `probability` to that P;
- put anything else the detector produced in `answers`;
- pass `segment=clip.segment`, the `MediaSegment` the clip was decoded from. It's optional: the detection nodes always set `segment` and `clip` to the segment they decoded before they publish, so every published `DetectionResult` points at its segment (and a `VisionResult` at the same one).

It runs on the graph's thread, one clip at a time, so it needs no locks; blocking calls (a model, an HTTP request) are fine. If it has a model to load, keep the constructor cheap and load it in `prepare()` (idempotent), and call that from `detect` too.


```python
from PIL import ImageStat
from visiongraph import DetectionResult
from visiongraph.detection import Detector

class BrightnessDetector(Detector):
    def detect(self, clip, query):
        p = sum(ImageStat.Stat(f.convert("L")).mean[0] for f in clip.frames) / len(clip.frames) / 255
        return DetectionResult(detected=p >= query.threshold, probability=p,
                         label_probabilities={"bright": p, "nothing": 1 - p},
                         targets=list(query.targets), answers={}, duration_s=clip.duration_s,
                         segment=clip.segment)
```

Plug it in like any other: `DetectionNode(BrightnessDetector(), Query(criteria={}, targets=["bright"], threshold=0.5))`, `ObjectDetectionNode(["bright"], BrightnessDetector())`, or the [default client](client.md)'s `detector=`.
