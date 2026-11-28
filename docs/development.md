# Development

## Tests

No models, GPU or API keys are needed. The media tests need ffmpeg; the WebSocket and OpenAI tests (against a local fake server) need the `ws` and `http` extras, and are skipped without them.

```bash
cd visiongraph
uv run --extra ws --extra http python -m unittest discover tests          # or: make test
```

## Building these docs

The docs are Markdown in `docs/`, built with [MkDocs](https://www.mkdocs.org/) and the [Material](https://squidfunk.github.io/mkdocs-material/) theme. The [API reference](api.md) is generated from the docstrings by [mkdocstrings](https://mkdocstrings.github.io/). The tools are in the `docs` dependency group of `pyproject.toml`.

```bash
cd visiongraph
make docs          # build the HTML into site/  (uv run --group docs mkdocs build --strict)
make docs-serve    # live preview at http://127.0.0.1:8000  (uv run --group docs mkdocs serve)
```

Without make, run the `uv run --group docs mkdocs ...` commands directly. `--strict` turns warnings (such as a broken link) into errors; CI builds the docs that way. The output folder `site/` is not committed.
