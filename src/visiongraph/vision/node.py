import logging
import time

from ..data import DetectionResult, VisionResult, fmt_time
from ..graph import Node
from ..media.frames import pick

log = logging.getLogger(__name__)

# The user message the VisionNode sends with the frames by default: where the clip is in the recording
# and what the detector found. What to describe is the system prompt, the one prompt you write.
PROMPT_TEMPLATE = "{segment}An object detector checked this clip:\n{detection_summary}"
SEGMENT_TEMPLATE = "This clip is {start}-{end} of a longer recording ({mode_hint}).\n"
MODE_HINTS = {"batch": "recorded earlier, not live", "realtime": "live video"}


class VisionNode(Node):
    """DetectionResult -> VisionResult: a Model (visiongraph.models) describes the clip, through
    `model.describe`. With `only_detected` (the default) it only runs when the detector found
    something. The VisionResult's `segment` is the DetectionResult's (the same object).

    Prompts: one, `system_prompt`, which says what to describe and how. Like Pipecat's LLM step
    (one `system_instruction`; the rest comes from the context), the user message is built from the
    clip: the frames, then `prompt_template` filled with {segment} (`segment_template` filled with
    the segment's {start}, {end} and {mode_hint} from `mode_hints`) and {detection_summary}. The
    three templates are keyword-only advanced settings (defaults PROMPT_TEMPLATE, SEGMENT_TEMPLATE,
    MODE_HINTS). `max_new_tokens` is a number or {mode: number}. Timings: vision_s, vision_tokens."""

    def __init__(self, model, system_prompt, *, prompt_template=PROMPT_TEMPLATE, segment_template=SEGMENT_TEMPLATE,
                 mode_hints=None, max_new_tokens=200, max_frames=32, max_px=448, only_detected=True):
        self.model = model
        self.system_prompt = system_prompt
        self.prompt_template = prompt_template
        self.segment_template = segment_template
        self.mode_hints = mode_hints or MODE_HINTS
        self.max_new_tokens = max_new_tokens
        self.max_frames = max_frames
        self.max_px = max_px
        self.only_detected = only_detected

    def setup(self):
        self.subscribe(DetectionResult, self.on_detection)

    async def on_detection(self, detection):
        if self.only_detected and not detection.detected:
            return
        clip = detection.clip
        if clip is None:
            raise ValueError("VisionNode needs the DetectionResult's clip (the frames a DetectionNode decoded)")
        seg = detection.segment or clip.segment
        if seg is None:
            raise ValueError("VisionNode needs the DetectionResult's segment")
        detection.segment = seg
        started = time.monotonic()
        frames, _ = pick(clip, self.max_frames)
        frames = [f.copy() for f in frames]
        for f in frames:
            f.thumbnail((self.max_px, self.max_px))
        fps = len(frames) / clip.duration_s if clip.duration_s > 0 else 1.0
        max_new = self.max_new_tokens
        end = seg.end_s if seg.end_s is not None else seg.start_s + clip.duration_s
        segment = self.segment_template.format(start=fmt_time(seg.start_s), end=fmt_time(end),
                                               mode_hint=self.mode_hints.get(seg.mode, seg.mode))
        if isinstance(max_new, dict):
            max_new = max_new.get(seg.mode, max(max_new.values()))
        prompt = self.prompt_template.format(segment=segment, detection_summary=detection.summary())
        text, stats = self.model.describe(frames, fps, self.system_prompt, prompt, max_new_tokens=max_new)
        seg.timings["vision_s"] = round(time.monotonic() - started, 2)
        seg.timings["vision_tokens"] = stats
        log.info("Description (%.2fs, %d frames): %s", time.monotonic() - started, len(frames), text[:200])
        await self.publish(VisionResult(text, seg, detection))
