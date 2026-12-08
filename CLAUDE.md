# CLAUDE.md

visiongraph: agents that watch video, as a graph of nodes. Read [README.md](README.md) for the layout and [docs/](docs/index.md) for the concepts. Standalone library: no app code here. Its main user is the claudecam video-analyzer runtime (`cerebrium/`), which depends on this repo by git URL, so an API change here needs a matching change there.

## Checks

```bash
uv run python -m unittest discover tests      # no GPU or models; the media tests need ffmpeg
uv run python -m py_compile examples/*/*.py
make docs                                     # MkDocs, strict: HTML into site/
```

## Rules

- **Keep docs current:** when behaviour or an API changes, update README.md, the page in `docs/` and the examples in the same change.
- **Conventional Commits:** `type(scope): summary`, imperative, lower case, no period. Breaking API changes use `!` and a `BREAKING CHANGE:` footer.
- **Every change goes through a PR:** branch from `main`, `gh pr create`, wait for CI (`.github/workflows/ci.yml`), then `gh pr merge --squash --delete-branch`. Never push to `main` directly or merge red.
- Never commit secrets, videos or `site/`.
- The docs are deployed to https://visiongraph-docs.vercel.app (Vercel project `visiongraph-docs`): `make docs`, then deploy `site/` with `vercel deploy --prod`. Deploy only when asked.
