# Detection

The detection step decides, for every segment, which of a set of labels appear in it. It's the cheap filter that runs on everything.

## Query

`Query(criteria, targets, threshold=0.8, instructions=...)`:

- `criteria`: `{label: description}`, including a `"nothing"` label;
- `targets`: the labels that count;
- a clip is `detected` when P(any target) ≥ `threshold`.

## DetectionNode

`DetectionNode(detector, query)` runs the detector on every `VideoClip` (from a `DecodeNode`) and publishes a `Detection` (and `detect_s` in the segment's timings).

## ObjectDetectionNode

`ObjectDetectionNode(objects, detector=None, threshold=0.5, fps=1.0, max_px=640)` answers one question per segment: is any of `objects` in it? It publishes a `Detection` for every `InputVideoSegment`.

```python
ObjectDetectionNode(["person", "dog"])                      # YOLO
ObjectDetectionNode("person", LayaDetector())                # any Detector
ObjectDetectionNode(["movement"], MotionDetector(), threshold=0.3)
```

- **It decodes a few frames itself** (`fps`, `max_px`) and leaves the segment's file in place. So it works right after a `CameraSource` or a `RingBuffer` on a camera, and right after a `TransportNode` on a server. Put it **before a `DecodeNode`**, which deletes the file once decoded.
- **The same node runs on either side.** On the client it decides what to send; on the server it detects in what arrives.
- **`detector`** is `YoloDetector()` by default, or any `Detector`. A segment is `detected` when P(any object) ≥ `threshold`.

`DetectionNode` is the other way in: it works on `VideoClip`s from a `DecodeNode` that other nodes share.

## YoloDetector

`YoloDetector(cfg=None, weights=None, names=None, input_size=416, min_confidence=0.25, nms=0.4)` runs YOLO with **OpenCV's DNN module**: no PyTorch, so it runs on a CPU or a Raspberry Pi (`pip install "visiongraph[yolo]"`).

- **The default model** is YOLOv4-tiny trained on the 80 **COCO** classes: person, bicycle, car, dog, cat, bird, and so on. It is downloaded once into `~/.cache/visiongraph/yolo`; `VISIONGRAPH_CACHE` changes the folder. `detector.labels` lists the classes.
- **Probabilities:** P(label) is the highest confidence of that label in any frame. P("nothing") is 1 minus the highest target's.
- **Boxes:** `answers["boxes"]` lists every target box as `{label, confidence, box: [x, y, w, h], time}`.
- **Any Darknet YOLO model** works: pass its `cfg`, `weights` and class `names`, as paths or URLs.
- Asking for a class the model doesn't know raises an error that lists the ones it knows.

## LayaDetector

`LayaDetector(vegaml=True, device="", frames=9, cell_px=512)` runs [Laya](https://pypi.org/project/laya/) in-process (`pip install "visiongraph[laya]"`).

- It tiles evenly spaced frames into **one contact sheet** and asks a `choice` question. Laya's own `predict(video=...)` answers from the speech transcript when a clip has speech, which would answer "is a person visible?" from audio.
- On the multimodal reader, yes/no questions returned ~1.0 for every clip, so it uses `choice` questions.

## Your own detector

Implement `Detector.detect(clip, query)` and return a `Detection`:

```python
from PIL import ImageStat
from visiongraph import Detection
from visiongraph.detection import Detector

class BrightnessDetector(Detector):
    def detect(self, clip, query):
        p = sum(ImageStat.Stat(f.convert("L")).mean[0] for f in clip.frames) / len(clip.frames) / 255
        return Detection(detected=p >= query.threshold, probability=p,
                         label_probabilities={"bright": p, "nothing": 1 - p},
                         targets=list(query.targets), answers={}, duration_s=clip.duration_s)
```
