# Detection

The detection step decides, for every segment, which of a set of labels appear in it. It's the cheap filter that runs on everything.

## Query

`Query(criteria, targets, threshold=0.8, instructions=...)`:

- `criteria`: `{label: description}`, including a `"nothing"` label;
- `targets`: the labels that count;
- a clip is `detected` when P(any target) ≥ `threshold`.

## DetectionNode

`DetectionNode(detector, query)` runs the detector on every `VideoClip` and publishes a `Detection` (and `detect_s` in the segment's timings).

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
