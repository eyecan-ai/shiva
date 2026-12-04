---
type: Playbook
title: Development
description: Environment setup, tests, linting and type checking, packaging, and documentation maintenance.
tags: [development, testing, linting, packaging, release]
sources:
  - resource: ../../pyproject.toml
  - resource: ../../Taskfile.yml
  - resource: ../../.coveragerc
  - resource: ../../shiva/__about__.py
  - resource: ../../.github/workflows/release.yml
  - resource: ../../tests/test_shiva.py
---

# Development

## Prepare the environment

The package declares Python `>=3.10,<3.13` and depends on `pydantic>=2,<3`,
`numpy`, `deepdiff`, `loguru`, and `rich`. The `dev` extra adds pytest,
pytest-asyncio, pytest-cov, ruff, and pyrefly. With [Task](https://taskfile.dev)
installed:

```bash
task install      # creates .venv and installs the package editable with [dev]
task test         # runs pytest; pass arguments after --, e.g. task test -- -k endianness
task format       # ruff format
task lint         # ruff check
task typecheck    # pyrefly check on shiva/ and tests/
```

Without Task, create a virtual environment and run
`pip install -e ".[dev]"`. All Taskfile tasks use `.venv/bin/python`, so no
activation is needed.

## Run checks

The pytest configuration is the `[tool.pytest.ini_options]` table of
[`pyproject.toml`](../../pyproject.toml). It requires `pytest-cov` and writes
coverage to the terminal and `htmlcov/` on every run; add `--no-cov` to skip it.
[`.coveragerc`](../../.coveragerc) measures branch coverage of `shiva`. The suite in
[`tests/test_shiva.py`](../../tests/test_shiva.py) has four classes:

| Class | Covers |
| --- | --- |
| `TestShivaModel` | Headers, CRC, magic number, `DataPackaging`. |
| `TestShivaMessage` | Serialization round trips, float64 handling, equality. |
| `TestShivaServer` | Both servers and the client: start/stop, forever mode, timeouts, error replies, unclosed clients, endianness. |
| `TestShivaBridge` | Model/message conversion and unsupported types. |

Server tests use real sockets on free local ports and some deliberately wait for
timeouts; the full run takes roughly 30 seconds. Select a class or `-k` expression
while iterating.

## Lint, format, and type check

Ruff (linting and formatting) and Pyrefly (type checking) run with their default
rules; `pyproject.toml` deliberately has no `[tool.ruff]` or Pyrefly settings, so
follow the findings rather than configuring them away. `task lint` and
`task format` cover the whole repository including `examples/`. `task typecheck`
covers `shiva/` and `tests/`: the examples import optional packages such as
OpenCV and a sibling module, which a default Pyrefly run cannot resolve. A
`# noqa` is used only for deliberate catch-all exception handlers in the servers
and for the `from_shiva_message` signature, which avoids `typing.Self` (3.11+) and
an extra dependency.

## Package and release

The version lives in [`shiva/__about__.py`](../../shiva/__about__.py) and is read
by Hatch. The `eyecan-shiva` distribution is built with Hatchling and includes
only `shiva/**/*.py`.

| Task | Effect |
| --- | --- |
| `task wheel:build` | Installs `build`, empties `dist/`, builds the wheel and sdist. |

Publishing is done by the [GitHub workflow](../../.github/workflows/release.yml),
not by a local task: for pull requests to `main` it runs the tests on Python 3.10
to 3.12, then builds and uploads the distribution to PyPI using a repository
secret. PyPI does not accept an already uploaded version, so a change to ship
needs a version bump in `__about__.py`.

## Maintain documentation

For documentation changes, validate YAML frontmatter and resolve local Markdown
links and each `sources[].resource` relative to its concept file. Keep the
[index](index.md) complete. Use `git diff --check` for whitespace errors. No
documentation generator or site build exists.
Add optional verification or review metadata only for checks actually performed.
