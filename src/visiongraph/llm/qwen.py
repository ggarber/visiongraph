"""Qwen3.5 running in-process (transformers). One instance can serve the vision node
(vision.HostedVisionModel) and the LLM node.

Messages use the OpenAI chat shape. A video goes in as {"type": "video"} in a user message
plus `video=` frames; tool calls come back parsed from Qwen's XML <tool_call> format.
"""

import json
import logging
import re
import threading
import time
import uuid

from ..device import pick_device
from .base import LLM

log = logging.getLogger(__name__)

_TOOL_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def _parse_value(v):
    v = v.strip()
    try:
        return json.loads(v)
    except ValueError:
        return v


def parse_tool_calls(text):
    """Split model output into (content, [{"id", "name", "arguments": dict}])."""
    calls = [
        {"id": "call_" + uuid.uuid4().hex[:8], "name": name,
         "arguments": {k: _parse_value(v) for k, v in _PARAM.findall(body)}}
        for name, body in _TOOL_CALL.findall(text)
    ]
    content = _TOOL_CALL.sub("", text).strip()
    return content, calls


class LocalQwen(LLM):
    def __init__(self, model_id="Qwen/Qwen3.5-2B", device="", thinking=False):
        """`thinking`: the default for calls that don't say."""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self.device = pick_device(torch, device)
        self.thinking = thinking
        if self.device == "cuda":
            # T4 (Turing) has no bf16; L4 (Ada) does.
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32  # cpu, and mps for local runs
        log.info("Loading %s on %s (%s)", model_id, self.device, dtype)
        self.processor = AutoProcessor.from_pretrained(model_id)
        # Straight onto the GPU: no full CPU copy first.
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=dtype, device_map=self.device).eval()
        self.model_id = model_id
        self.gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" else self.device
        self._lock = threading.Lock()  # one generation at a time on the shared GPU

    def generate(self, messages, *, tools=None, video=None, max_new_tokens=512, thinking=None):
        """`video` = (list of PIL frames, fps they were sampled at), or None.

        Returns (text, stats) where stats = {"prompt", "new", "s"}."""
        from transformers.video_utils import VideoMetadata

        started = time.monotonic()
        text = self.processor.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=False,
            enable_thinking=self.thinking if thinking is None else thinking,
        )
        kwargs = {}
        if video is not None:
            frames, fps = video
            kwargs = {
                "videos": [frames],
                "video_metadata": [VideoMetadata(total_num_frames=len(frames), fps=fps,
                                                 frames_indices=list(range(len(frames))))],
                "do_sample_frames": False,  # frames are already sampled
                "cap_pixels_per_frame": True,  # reference per-frame pixel cap: fewer tokens
            }
        inputs = self.processor(text=[text], return_tensors="pt", **kwargs).to(self.device)
        with self._lock, self._torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1]:]
        result = _THINK.sub("", self.processor.decode(new, skip_special_tokens=True)).strip()
        stats = {"prompt": int(inputs["input_ids"].shape[1]), "new": int(len(new)),
                 "s": round(time.monotonic() - started, 2)}
        log.info("qwen: %s", stats)
        return result, stats

    def chat(self, messages, *, tools=None, max_new_tokens=512, thinking=None):
        text, stats = self.generate(messages, tools=tools, max_new_tokens=max_new_tokens, thinking=thinking)
        content, calls = parse_tool_calls(text)
        return content, calls, stats
