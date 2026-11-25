# Tools

The planning step (`LLMNode`) calls tools. A tool is a function the model can call with JSON arguments.

## Tool

```python
from visiongraph.llm import Tool

alert = Tool(
    name="send_alert",
    description="Notify the owner about something that needs attention.",
    parameters={"type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"]},          # JSON Schema of the arguments
    fn=lambda args: {"sent": True},                # gets the arguments dict, returns JSON-serializable data
)
```

If `fn` raises, the model gets `{"error": "..."}` and can react to it.

## Giving tools to the step

Pass a list of `Tool`s, or a `Toolset`, to the constructor:

```python
node = LLMNode(qwen, "You watch a camera.", toolset=[alert])
# or: toolset = Toolset([alert]); node = LLMNode(qwen, "...", toolset=toolset)
```

A `Toolset` you pass is used as is, not copied. Changes you make to it later are seen by the node. `node.tools` is the set.

## Changing tools at any time

The set can be changed **at any point**: before the stream starts, while it runs, from another thread, or from **inside a tool** while the step's tool loop is running. The loop reads the set at every turn, so a change is offered to the model on its next turn.

```python
node.tools.add(Tool("open_gate", "Open the garden gate.", {"type": "object"}, open_gate))
node.tools.add(new_alert, replace=True)                 # same name: replace it
node.tools.update("send_alert", description="Only for intruders.")   # atomic; can also rename
node.tools.remove("open_gate")
node.tools.clear()
```

| method | does |
|---|---|
| `add(tool, replace=False)` | adds a tool; a name already in the set raises `ValueError` unless `replace` |
| `remove(name)` | removes it and returns it, or `None` |
| `update(name, **fields)` | changes `description`, `parameters`, `fn` or `name`, atomically (readers see the old tool or the new one); `KeyError` if missing |
| `clear()` | removes every tool |
| `get(name)`, `names()`, `name in set`, `len(set)`, `iter(set)` | reading |
| `tools` | a snapshot `{name: Tool}`; changing it doesn't change the set |
| `schemas()`, `call(name, arguments)` | what the node uses |

`Toolset` is thread-safe. Tools run outside its lock, so a tool can change the set without deadlocking. A tool removed while the loop runs answers `{"error": "unknown tool <name>"}` if the model still calls it.

### Example: a tool that unlocks another

```python
node = LLMNode(qwen, "You guard the garden.", toolset=[])

def check_badge(args):
    if args.get("badge") == "1234":
        node.tools.add(Tool("open_gate", "Open the gate.", {"type": "object"}, open_gate))
        node.tools.remove("check_badge")
        return {"valid": True}
    return {"valid": False}

node.tools.add(Tool("check_badge", "Check a badge number.",
                    {"type": "object", "properties": {"badge": {"type": "string"}}}, check_badge))
```

The model is offered `check_badge` first. After a valid badge, its next turn offers `open_gate` instead.
