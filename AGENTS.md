# Repository Agent Instructions (`code-inspector`)

- Language & Toolchain: Python 3.14+ managed with `uv`.
- Pure Core Rule: Keep `src/code_inspector/core/` free of OS, filesystem, subprocess, network, and wall-clock side effects.
- Testing Rule: No `unittest.mock` or `MagicMock` (`POISON_UNITTEST_MOCK = True` in `tests/conftest.py`).
- Gate Command: `uv run ruff check . && uv run ruff format --check . && uv run mypy --strict src tests && uv run pytest -q`
