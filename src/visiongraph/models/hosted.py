"""HostedModel: Qwen3.5 running in this process (transformers). One instance can serve the
VisionNode and the AgentNode: a lock keeps one generation at a time on the shared GPU.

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
from .base import Model

log = logging.getLogger(__name__)

_TOOL_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)
_SPECIAL = re.compile(r"<\|[a-z_]+\|>")


def _parse_value(v):
    v = v.strip()
    try:
        return json.loads(v)
    except ValueError:
        return v


# Text the model only writes when it runs past the end of its own turn and starts writing the next
# ones (a tool's answer, the user): nothing from there on is the model's.
_RUN_ON = re.compile(r"<\|im_end\|>|<\|im_start\|>|<tool_response>|\n(?:user|assistant)\n", re.S)


def own_turn(text):
    """The part of `text` the model wrote as its own turn: everything before it starts inventing the
    next turns (a <tool_response> or another speaker's turn)."""
    m = _RUN_ON.search(text)
    return text if m is None else text[:m.start()]


def parse_tool_calls(text):
    """Split model output into (content, [{"id", "name", "arguments": dict}]). Only the model's own
    turn counts: tool calls in turns it invented after it (a run-on past <|im_end|>) are ignored."""
    text = own_turn(text)
    calls = [
        {"id": "call_" + uuid.uuid4().hex[:8], "name": name,
         "arguments": {k: _parse_value(v) for k, v in _PARAM.findall(body)}}
        for name, body in _TOOL_CALL.findall(text)
    ]
    content = _TOOL_CALL.sub("", text).strip()
    return content, calls


class HostedModel(Model):
    """Qwen3.5 in this process, on cuda, mps or cpu (pip install "visiongraph[qwen]")."""

    def __init__(self, model_id="Qwen/Qwen3.5-2B", device="", thinking=False):
        """`device`: empty picks cuda, then mps, then cpu. `thinking`: the default for calls that
        don't say."""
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
        # Stop at the end of the model's turn. The checkpoint's config only names <|endoftext|>, so
        # without this the model runs past <|im_end|> and writes the next turns itself, including
        # made-up tool results and more tool calls.
        tok = self.processor.tokenizer
        self.stop_ids = [i for i in {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id,
                                     tok.convert_tokens_to_ids("<|endoftext|>")}
                         if isinstance(i, int) and i >= 0 and i != tok.unk_token_id]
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
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      eos_token_id=self.stop_ids or None)
        new = out[0, inputs["input_ids"].shape[1]:]
        # Keep the special tokens to find where the turn ends, then drop them.
        raw = own_turn(self.processor.decode(new, skip_special_tokens=False))
        result = _THINK.sub("", _SPECIAL.sub("", raw)).strip()
        stats = {"prompt": int(inputs["input_ids"].shape[1]), "new": int(len(new)),
                 "s": round(time.monotonic() - started, 2)}
        log.info("qwen: %s", stats)
        return result, stats

    def describe(self, frames, fps, system, prompt, max_new_tokens=200):
        frames = list(frames[: len(frames) - len(frames) % 2] or frames * 2)  # Qwen pairs frames
        return super().describe(frames, fps, system, prompt, max_new_tokens=max_new_tokens)

    def chat(self, messages, *, tools=None, max_new_tokens=512, thinking=None):
        text, stats = self.generate(messages, tools=tools, max_new_tokens=max_new_tokens, thinking=thinking)
        content, calls = parse_tool_calls(text)
        return content, calls, stats
