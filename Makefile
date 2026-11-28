# visiongraph tasks. The docs tools are in the "docs" dependency group (pyproject.toml).
.PHONY: test docs docs-serve

test:
	uv run --extra ws --extra http python -m unittest discover tests

docs:            ## HTML into site/
	uv run --group docs mkdocs build --strict

docs-serve:      ## live preview at http://127.0.0.1:8000
	uv run --group docs mkdocs serve
