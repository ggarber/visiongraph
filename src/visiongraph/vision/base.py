"""Vision models: frames + a prompt -> text."""

import base64
import io
import os
import time


class VisionModel:
    def describe(self, frames, fps, system, prompt, max_new_tokens=200):
        """`frames`: PIL images sampled at `fps`. Returns (text, stats {prompt, new, s})."""
        raise NotImplementedError


class HostedVisionModel(VisionModel):
    """A model running in this process, through an llm.LLM that accepts video (e.g. llm.LocalQwen).
    The same instance can serve the LLM node too."""

    def __init__(self, llm):
        self.llm = llm

    def describe(self, frames, fps, system, prompt, max_new_tokens=200):
        frames = list(frames[: len(frames) - len(frames) % 2] or frames * 2)  # Qwen pairs frames
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]},
        ]
        return self.llm.generate(messages, video=(frames, fps), max_new_tokens=max_new_tokens)


class OpenAIVisionModel(VisionModel):
    """An OpenAI chat model; the frames go in as JPEG images. Needs OPENAI_API_KEY (or `api_key`)."""

    def __init__(self, model="gpt-4.1-mini", api_key=None, base_url="https://api.openai.com/v1", timeout_s=60):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout_s = timeout_s

    @staticmethod
    def _image(frame):
        buf = io.BytesIO()
        frame.save(buf, format="JPEG", quality=85)
        return {"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), "detail": "low"}}

    def describe(self, frames, fps, system, prompt, max_new_tokens=200):
        import httpx

        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        started = time.monotonic()
        content = [{"type": "text", "text": "%d frames of a video, %.2f frames per second, in order." % (len(frames), fps)}]
        content += [self._image(f) for f in frames]
        content.append({"type": "text", "text": prompt})
        resp = httpx.post(self.url, timeout=self.timeout_s, headers={"Authorization": "Bearer " + self.api_key},
                          json={"model": self.model, "max_completion_tokens": max_new_tokens, "messages": [
                              {"role": "system", "content": system}, {"role": "user", "content": content}]})
        resp.raise_for_status()
        body = resp.json()
        usage = body.get("usage") or {}
        stats = {"prompt": usage.get("prompt_tokens"), "new": usage.get("completion_tokens"),
                 "s": round(time.monotonic() - started, 2)}
        return (body["choices"][0]["message"].get("content") or "").strip(), stats
