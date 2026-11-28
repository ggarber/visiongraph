"""Laya, running in-process: decides which labels appear in a clip.

Laya (open, Apache-2.0 counterpart of the hosted Jev API) answers typed questions with
probabilities. `vegaml=True` loads its multimodal reader (nandakishorm/vega-U, ~0.8B), which
can read images. Evenly spaced frames are tiled into one contact sheet and sent as an image:
Laya's own `predict(video=...)` decides on the speech transcript whenever the clip has speech,
which would answer "is a person visible?" from audio instead of pixels. The question is a
`choice` question: on the vegaml reader, yes/no ("noul") questions returned ~1.0 for every clip.
"""

import logging
import time

from ..data import DetectionResult
from ..device import pick_device
from ..media.frames import pick
from .base import Detector

log = logging.getLogger(__name__)

QUESTION = "subject"


class LayaDetector(Detector):
    def __init__(self, vegaml=True, device="", frames=9, cell_px=512):
        """`frames` evenly spaced frames are tiled into one contact sheet of `cell_px` cells."""
        import laya
        import torch

        device = pick_device(torch, device)
        log.info("Loading Laya (vegaml=%s) on %s", vegaml, device)
        self.agent = laya.Agent(vegaml=vegaml, device=device)
        self.frames = frames
        self.cell_px = cell_px

    def detect(self, clip, query):
        from laya import video as lv

        started = time.monotonic()
        frames, times = pick(clip, self.frames)
        sheet = lv.contact_sheet(frames, cell=self.cell_px)
        question = {"type": "choice", "instructions": query.instructions, "criteria": query.criteria}
        answers = self.agent.predict(image=sheet, questions={QUESTION: question})["answers"]
        probs = {k: round(float(v), 4) for k, v in answers[QUESTION]["probabilities"].items()}
        p = sum(probs.get(label, 0.0) for label in query.targets)
        result = DetectionResult(
            detected=p >= query.threshold,
            probability=round(p, 4),
            label_probabilities=probs,
            targets=list(query.targets),
            answers=answers,
            duration_s=clip.duration_s,
            frame_times_s=times,
            segment=clip.segment,
        )
        log.info("DetectionResult: %s (%.2fs)", result.summary(), time.monotonic() - started)
        return result
