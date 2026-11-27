import logging
import time

from ..data import Detection, VisionResult, fmt_time
from ..graph import Node
from ..video.frames import pick

log = logging.getLogger(__name__)


class VisionNode(Node):
    """Detection -> VisionResult: a vision model describes the clip. With `only_detected` (the
    default) it only runs when the detector found something.

    The prompt is `prompt_template` formatted with {segment} (`segment_template` filled with the
    segment's {start}, {end} and {mode_hint} from `mode_hints`), {detection_summary} and
    {instructions}. `max_new_tokens` is a number or {mode: number}. Timings: vision_s, vision_tokens."""

    def __init__(self, model, system_prompt, instructions, prompt_template="{segment}{detection_summary}\n\n{instructions}",
                 segment_template="This clip is {start}-{end} of a longer recording ({mode_hint}).\n",
                 mode_hints=None, max_new_tokens=200, max_frames=32, max_px=448, only_detected=True):
        self.model = model
        self.system_prompt = system_prompt
        self.instructions = instructions
        self.prompt_template = prompt_template
        self.segment_template = segment_template
        self.mode_hints = mode_hints or {"batch": "recorded earlier, not live", "realtime": "live video"}
        self.max_new_tokens = max_new_tokens
        self.max_frames = max_frames
        self.max_px = max_px
        self.only_detected = only_detected

    def setup(self):
        self.subscribe(Detection, self.on_detection)

    async def on_detection(self, detection):
        if self.only_detected and not detection.detected:
            return
        clip, seg = detection.clip, detection.segment
        started = time.monotonic()
        frames, _ = pick(clip, self.max_frames)
        frames = [f.copy() for f in frames]
        for f in frames:
            f.thumbnail((self.max_px, self.max_px))
        fps = len(frames) / clip.duration_s if clip.duration_s > 0 else 1.0
        segment, max_new = "", self.max_new_tokens
        if seg is not None:
            end = seg.end_s if seg.end_s is not None else seg.start_s + clip.duration_s
            segment = self.segment_template.format(start=fmt_time(seg.start_s), end=fmt_time(end),
                                                   mode_hint=self.mode_hints.get(seg.mode, seg.mode))
            if isinstance(max_new, dict):
                max_new = max_new[seg.mode]
        elif isinstance(max_new, dict):
            max_new = max(max_new.values())
        prompt = self.prompt_template.format(segment=segment, detection_summary=detection.summary(),
                                             instructions=self.instructions)
        text, stats = self.model.describe(frames, fps, self.system_prompt, prompt, max_new_tokens=max_new)
        if seg is not None:
            seg.timings["vision_s"] = round(time.monotonic() - started, 2)
            seg.timings["vision_tokens"] = stats
        log.info("Description (%.2fs, %d frames): %s", time.monotonic() - started, len(frames), text[:200])
        await self.publish(VisionResult(text, seg, detection))
