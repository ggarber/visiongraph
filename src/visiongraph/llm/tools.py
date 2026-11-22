import logging
from dataclasses import dataclass
from typing import Any, Callable

log = logging.getLogger(__name__)


@dataclass
class Tool:
    """A function the LLM can call. `parameters` is a JSON Schema; `fn(arguments: dict)` returns
    something JSON-serializable."""
    name: str
    description: str
    parameters: dict
    fn: Callable[[dict], Any]

    def schema(self):
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}


class Toolset:
    def __init__(self, tools=()):
        self.tools = {t.name: t for t in tools}

    def schemas(self):
        return [t.schema() for t in self.tools.values()]

    def call(self, name, arguments):
        """The tool's result; failures come back as {"error": ...} for the model to read."""
        tool = self.tools.get(name)
        if tool is None:
            return {"error": "unknown tool %s" % name}
        try:
            return tool.fn(arguments)
        except Exception as e:
            log.exception("Tool %s failed", name)
            return {"error": str(e)}
