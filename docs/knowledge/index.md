---
okf_version: "0.2"
---

# Shiva knowledge

## Understand the repository

- [Architecture](architecture.md) - Modules, message flow, and the threaded and asyncio servers and client.
- [Wire protocol](wire-protocol.md) - Byte layout, headers, dtype table, limits, and reserved namespaces.

## Work on the repository

- [Using Shiva](using-shiva.md) - Building servers, clients, and Pydantic-bridged messages, and the caveats of each.
- [Development](development.md) - Environment setup, tests, linting and type checking, and packaging.

## About this bundle

These source-linked guides use
[Open Knowledge Format 0.2](https://github.com/GoogleCloudPlatform/open-knowledge-format/blob/main/SPEC.md).
Read this index first and open the concepts relevant to the task. Each concept's
YAML `sources` names its implementation evidence; relative paths resolve from
that concept's directory. Follow the sources for exact behavior and update the
guide when the implementation changes.

The bundle is maintained alongside the repository and references code outside
`docs/knowledge/`; retain the checkout when distributing it. It requires no
documentation build or runtime imports. Optional trust metadata is omitted;
these pages do not claim independent verification or human review.

[AGENTS.md](../../AGENTS.md) provides repository working instructions.
[README.md](../../README.md) explains the protocol and usage, and
[ARTIFACTS.yaml](../../ARTIFACTS.yaml) declares deliverable families.
