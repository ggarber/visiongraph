class LLM:
    """A chat model. Messages and tool schemas use the OpenAI chat shape."""

    def generate(self, messages, *, tools=None, video=None, max_new_tokens=512, thinking=None):
        """Returns (text, stats {prompt, new, s}). `video` = (PIL frames, fps) for models that read video."""
        raise NotImplementedError

    def chat(self, messages, *, tools=None, max_new_tokens=512, thinking=None):
        """Returns (content, tool_calls [{id, name, arguments}], stats)."""
        raise NotImplementedError
