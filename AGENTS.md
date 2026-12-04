# Working on Shiva

Shiva is a small Python library implementing a synchronous request/response
binary protocol for sending numpy tensors, JSON metadata, and a namespace over
TCP. Start with [README.md](README.md) for the protocol and usage, then choose the
relevant guide from the [knowledge index](docs/knowledge/index.md). Work from the
repository root and preserve unrelated changes.

## Find the responsible module

| Task | Start here |
| --- | --- |
| Header layout, CRC, magic number, dtype table, constants | `shiva/model.py` |
| Message encoding/decoding, blocking and asyncio socket I/O, error messages | `shiva/messages.py` |
| Threaded or asyncio server, connection lifecycle, shutdown | `shiva/servers.py` |
| Async client | `shiva/clients.py` |
| Pydantic model to message conversion | `shiva/bridges.py` |
| Public imports | `shiva/__init__.py` (add new public names here) |
| Version | `shiva/__about__.py` (read by Hatch) |
| Packaging, tasks, release | `pyproject.toml`, `Taskfile.yml`, `.github/workflows/release.yml`, `ARTIFACTS.yaml` |
| Other-language clients and runnable demos | `examples/` (the C++ client re-implements the wire format) |

Read the [architecture](docs/knowledge/architecture.md) before touching
connection handling, and the [wire protocol](docs/knowledge/wire-protocol.md)
before changing anything that is serialized. The protocol is shared with
independent implementations (such as `examples/cpp_client/Shiva.hpp` and clients
in other projects); an incompatible change breaks peers that are not in this
repository.

## Environment and checks

- Python is `>=3.10,<3.13`; CI runs 3.10, 3.11, and 3.12.
- `task install` creates `.venv` and installs the package editable with the
  `dev` extra; `task test` runs pytest (`task test -- -k server` passes extra
  arguments). Without Task: `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`.
- The pytest configuration lives in `pyproject.toml`: it requires `pytest-cov` and
  writes terminal and `htmlcov/` coverage reports on every run (`--no-cov`
  disables them). Tests open real TCP sockets on
  localhost and include timeouts, so the suite takes about 30 seconds.
- Code is formatted and linted with ruff and type checked with pyrefly, both with
  their default rules and no configuration in `pyproject.toml`. Run `task format`,
  `task lint` and `task typecheck` before finishing; the type check covers `shiva/`
  and `tests/`, not `examples/`. Prefer fixing a finding over a `# noqa`; the
  existing ones mark deliberate catch-alls and a signature that must work on 3.10.
- Examples are not covered by tests; run them manually (server first, then client)
  when you change the public API they use.
- For documentation-only changes, check YAML frontmatter, local links and source
  paths, and `git diff --check`. Runtime tests are unnecessary for prose-only changes.

## Change conventions

- Integers and tensor payloads are big endian on the wire; `GlobalHeader` and
  `TensorHeader` use `struct` formats starting with `!`. Keep
  `TensorDataTypes` ids stable: they are part of the protocol, and id `2` is kept
  for decoding only.
- The blocking and asyncio code paths in `shiva/messages.py`, and the two
  servers, duplicate the same protocol logic. Change both together and keep the
  matching tests in `tests/test_shiva.py` in sync.
- Tests get free ports from pytest-asyncio's `unused_tcp_port` fixture and share
  the callback helpers defined at the top of `tests/test_shiva.py`; reuse them.
  Server shutdown, client-left-open, and endianness cases are covered there; keep
  shutdown paths free of hangs, which Python 3.12 made visible.
- The package has no command-line interface; do not document one.
- Version bumps go in `shiva/__about__.py` only.
- Do not print or commit credentials. Publishing happens only through the GitHub
  Actions release workflow when a pull request targets `main`; there is no local
  push task, so do not upload from a workstation.

## Documentation maintenance

- `README.md` owns the overview, protocol description, and usage; `ARTIFACTS.yaml`
  owns deliverable declarations. This file owns working instructions.
- `docs/knowledge/` is an Open Knowledge Format 0.2 bundle. Keep each concept's
  `type`, `title`, `description`, and `sources` accurate; relative source paths
  resolve from the concept file. The root `index.md` has only `okf_version` in its
  frontmatter. Add new concepts to the index and cross-link related guides.
- Keep exact formats in code and cite the implementing files rather than copying
  them wholesale. Update the affected guide when behavior changes.
- Record verification or human-review metadata only when that verification or
  review actually occurred. Git history is the change log.
- `docs/` also holds the README images and `Shiva.pptx`; do not move them without
  updating the README links.
