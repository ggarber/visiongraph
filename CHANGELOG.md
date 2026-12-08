# Changelog

All notable changes to visiongraph (on PyPI: `visiongraph-agents`). The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, a minor version may break the API).

## Unreleased

### Changed
- **Breaking:** `ObjectDetectionNode` is merged into `DetectionNode`. `DetectionNode(query, detector=None, ...)` takes a `Query` or object names (`"person, dog"`), defaults to `YoloDetector()`, and its `threshold` overrides the query's.
- The PyPI distribution is named `visiongraph-agents` (the import name stays `visiongraph`).

### Added
- `visiongraph.__version__`.
- CI runs the examples end to end, lints with ruff, and builds the docs and the package. The docs are published on every change to `main`, and a `vX.Y.Z` tag publishes to PyPI.

## 0.1.0

First version, developed inside the claudecam repository.
