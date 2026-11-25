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
