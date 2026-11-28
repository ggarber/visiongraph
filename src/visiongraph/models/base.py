class Model:
    """A model the VisionNode and the AgentNode share: it chats (with tools) and reads video.

    Messages and tool schemas use the OpenAI chat shape. A video goes in a user message as
    {"type": "video"}, with the frames passed as `video=(frames, fps)`. Every method returns
    `stats` = {"prompt", "new", "s"}: prompt and new tokens, and seconds."""

    def generate(self, messages, *, tools=None, video=None, max_new_tokens=512, thinking=None):
        """Returns (text, stats). `video` = (PIL frames, fps they were sampled at), or None.
        `thinking` turns reasoning on or off for models that have the switch (None: the model's
        default)."""
        raise NotImplementedError

    def chat(self, messages, *, tools=None, max_new_tokens=512, thinking=None):
        """One turn with tools: (content, tool_calls [{id, name, arguments: dict}], stats)."""
        raise NotImplementedError

    def describe(self, frames, fps, system, prompt, max_new_tokens=200):
        """`frames`: PIL images sampled at `fps`. Returns (text, stats). The default asks
        `generate` with the frames as a video in front of `prompt`."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]},
        ]
        return self.generate(messages, video=(list(frames), fps), max_new_tokens=max_new_tokens)
