# Examples

Both are in [`examples/`](https://github.com/ggarber/claudecam/tree/main/visiongraph/examples).

## print_detections.py

A detector and a node of your own, no model or GPU needed. It prints one context line per 5 s segment.

```bash
python examples/print_detections.py video.mp4
```

## alert_on_person.py

The full loop:
1. Laya detects a person.
2. Qwen describes what they do.
3. Qwen decides whether to call a `send_alert` tool, throttled by a `Notifier`.

```bash
pip install "visiongraph[laya,qwen]"
python examples/alert_on_person.py video.mp4      # downloads the models once
```

Use `QWEN_MODEL_ID=Qwen/Qwen3.5-0.8B` on a small machine.

## distributed.py

One agent on two machines, connected by a [TransportNode](transport.md) over a WebSocket:

- the **client** (e.g. a camera) decodes the video and detects objects;
- the **server** plans, with the client's detections added to its context. Its tool results and answer come back to the client.

```bash
pip install "visiongraph[ws]"
python examples/distributed.py server                               # listens on ws://0.0.0.0:8765
python examples/distributed.py client video.mp4 --url ws://SERVER:8765
```

```
client  detected   0 movement (p=1.00)
server  context    [00:00-00:05 batch] movement (p=1.00)
server  tool       send_alert {'message': 'Seen: [00:00-00:05 batch] movement (p=1.00)'}
server  response   Alerted the owner.
```

No model is needed by default:
- **Detection:** a motion detector. `--detector laya` uses Laya on the client instead.
- **Planning:** a rule-based stand-in for the LLM. `--llm qwen` uses Qwen3.5 on the server instead.

Add `TRACE=1` to either side to [trace](tracing.md) what flows through it.
