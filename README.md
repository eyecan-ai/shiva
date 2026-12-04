# Shiva

<img src='docs/images/logo.jpeg' height=400 width=400 />

Shiva is a Python library and binary protocol for exchanging numpy tensors and
JSON metadata between programs over TCP. Application developers import it to write
a server that answers requests, or a client that sends them, without designing a
wire format: each request is a message made of any number of tensors (for example
camera images or detection arrays), a JSON metadata object, and a namespace string
that can be used as a command name. For every message a client sends, the server
answers synchronously with exactly one message.

Shiva is a transport layer only. It does not define commands, route messages,
authenticate peers, store data, or run models; the applications built on it give
the namespace, metadata and tensors their meaning. The protocol is language
independent, and the repository includes a C++ client as a second implementation.

For repository work, start with [AGENTS.md](AGENTS.md) and the
[knowledge index](docs/knowledge/index.md) for architecture, the wire protocol,
usage patterns and development checks. The guides form a source-linked
[Open Knowledge Format 0.2](https://github.com/GoogleCloudPlatform/open-knowledge-format/blob/main/SPEC.md)
bundle and can be read directly as Markdown.

## Table of contents

- [Shiva](#shiva)
  - [Table of contents](#table-of-contents)
  - [Interfaces and repository layout](#interfaces-and-repository-layout)
  - [Inputs, outputs, and state](#inputs-outputs-and-state)
  - [Installation](#installation)
  - [Example: a tensor round trip](#example-a-tensor-round-trip)
  - [Limitations](#limitations)
  - [Introduction](#introduction)
    - [Message](#message)
    - [Chunks](#chunks)
      - [Magic Number \& CRC](#magic-number--crc)
  - [Data](#data)
    - [Metadata](#metadata)
    - [Namespace (aka. Command)](#namespace-aka-command)
    - [Tensor](#tensor)
  - [Examples](#examples)
  - [Dependencies and relationships](#dependencies-and-relationships)
  - [Artifacts and releases](#artifacts-and-releases)

## Interfaces and repository layout

The primary interface is the `shiva` Python package; everything below is imported
from it.

| Class | Consumer and purpose |
| --- | --- |
| `ShivaServer` | Serves messages with a synchronous callback, using one thread per connection. |
| `ShivaServerAsync` | Serves messages with an `async` callback on an asyncio event loop. |
| `ShivaClientAsync` | Connects to a server and sends a message, awaiting the response. There is no synchronous Python client. |
| `ShivaMessage` | The message type: `metadata` (dict), `tensors` (list of numpy arrays), `namespace`, and the peer `sender`. It can also be serialized to and parsed from bytes. |
| `ShivaBridge` | Base class that converts a Pydantic model to a message and back. |
| `ShivaErrorMessage` | The reply a server sends when a callback raises; its namespace is `!error`. |

Servers listen on port 6174 by default. Applications written in other languages
implement the [wire protocol](docs/knowledge/wire-protocol.md) directly; see the
[C++ client example](examples/cpp_client/README.md). The Python package has no
configuration, authentication, or environment variables.

| Path | Responsibility |
| --- | --- |
| [`shiva/`](shiva/) | The library: headers and constants (`model.py`), messages and I/O (`messages.py`), servers, client, and the Pydantic bridge. |
| [`tests/`](tests/) | Pytest suite using real local sockets. |
| [`examples/`](examples/README.md) | Runnable client/server demos, a C++ client, and a REST connector. |
| [`docs/`](docs/knowledge/index.md) | Knowledge base, plus the images and slides used by this README. |

## Inputs, outputs, and state

Inputs are bytes read from a TCP stream, parsed into a `ShivaMessage`: tensors of
the [supported dtypes](#tensor), a JSON metadata object, and a namespace string.
Outputs are the same structure, written back by the server callback's return value.
Tensors are always big endian on the wire and are converted to native byte order
on receipt. A tensor dtype outside the supported table cannot be sent.

The library keeps no persistent state, writes no files, and holds only the
open connections of a running server. Messages are not stored, replayed or
acknowledged beyond the single response.

## Installation

Shiva supports Python 3.10 to 3.12.

```bash
pip install eyecan-shiva
```

To work on the repository, install [Task](https://taskfile.dev) and run:

```bash
task install     # creates .venv and installs shiva editable with the dev extra
task test        # runs the test suite
task format      # formats the code with ruff
task lint        # lints the code with ruff
task typecheck   # type checks shiva/ and tests/ with pyrefly
```

## Example: a tensor round trip

The following script starts a server in the same process that returns every tensor
increased by one, sends it a 2x3 `uint8` array, and prints the reply. It needs only
the installed package and a free local port 6174.

```python
import asyncio

import numpy as np

import shiva as shv


async def increment(message: shv.ShivaMessage) -> shv.ShivaMessage:
    """Return the request tensors plus one, echoing the metadata."""
    return shv.ShivaMessage(
        metadata=message.metadata,
        tensors=[tensor + 1 for tensor in message.tensors],
        namespace="reply",
    )


async def main() -> None:
    server = shv.ShivaServerAsync(on_new_message_callback=increment)
    await server.wait_for_connections("127.0.0.1", 6174, forever=False)

    client = await shv.ShivaClientAsync.create_and_connect("127.0.0.1", 6174)
    request = shv.ShivaMessage(
        metadata={"frame": 7},
        tensors=[np.zeros((2, 3), dtype=np.uint8)],
        namespace="increment",
    )
    reply = await client.send_message(request, timeout=5)
    print(
        reply.namespace,
        reply.metadata,
        reply.tensors[0].dtype,
        reply.tensors[0].tolist(),
    )

    await client.disconnect()
    await server.close()


asyncio.run(main())
```

Expected output (preceded by `DEBUG` log lines, see below):

```text
reply {'frame': 7} uint8 [[1, 1, 1], [1, 1, 1]]
```

For servers that run until stopped, the separate [simple client/server](examples/simple_client_server/README.md)
and [inference server](examples/inference_server_demo/README.md) examples show
`forever=True` and namespace-based commands.

## Limitations

- One request gets one response; messages on a connection must alternate. There is
  no streaming, multiplexing, TLS or authentication, so run it on trusted networks.
- Header fields limit a message to 255 tensors, a 255-byte namespace and
  metadata below 2 GiB. Metadata must be JSON-serializable; tensors must use one of
  the supported dtypes.
- `ShivaServer` accepts connections with a backlog of 1 and needs an
  `on_connection_lost` callback to end a disconnected client's thread loop.
- The asyncio paths log every message at `DEBUG` through `loguru`; call
  `logger.disable("shiva")` to silence them.
- There is no command-line interface; Shiva is used by importing the package.

Details and their code references are in the
[architecture](docs/knowledge/architecture.md) and
[wire protocol](docs/knowledge/wire-protocol.md) guides.

## Introduction

### Message

The **Shiva** Message is a binary flow of the following chunks:

<img src='docs/images/Message.png'/>

The protocol is based on a 'Send Message / Receive Message' flow. For each message sent from the client, the server will respond synchronously with another message. The format of the message is detailed in the following section, the content of the variable part of the message, i.e., tensors/metadata/namespace, is determined by the business logic and can be any data the application requires.

### Chunks

Message chunks are made as follows:

<img src='docs/images/MessageZoom.png' />

<br>

> :warning: All integers (**uint32**) in headers as well as tensors data are encoded in **big endian** during send and receive.
>
> The exact field widths and limits of the header (for example at most 255 tensors and a 255-byte namespace) are listed in the [wire protocol guide](docs/knowledge/wire-protocol.md).

#### Magic Number & CRC

The magic number serves as a signal lock; it can be valuable in a byte streaming channel to indicate the start of a message. In the current implementation, the magic number is composed of 4 unsigned bytes: `(6, 66, 11, 1)`.

The double CRC at the end of the header is useful for checking and validating the content of the header. Both CRCs are unsigned bytes, and their values are the sum modulo 256 of the preceding numbers. See [python implementation](https://github.com/eyecan-ai/shiva/blob/f4d29ecc9c97ee5984b8128f20c1e2b3f32a98e4/shiva/__init__.py#L151) for an example

## Data

### Metadata

The metadata is a generic JSON string.

### Namespace (aka. Command)

The namespace is a generic string that can be used, for example, to route the message to the right handler.

### Tensor

Each tensor can be a multi-dimensional array of any type. Hence, the tensor has a **rank**, a **shape** and a **type**. The rank is the number of dimensions, the shape is a list of integers, one per dimension, and the type is a string that can be one of the following map:

```
{
    float16: 0,
    float32: 1,
    uint8: 3,
    int8: 4,
    uint16: 5,
    int16: 6,
    uint32: 7,
    int32: 8,
    uint64: 9,
    int64: 10,
    double: 11,
    longdouble: 12,
    longlong: 13,
    complex64: 14,
    complex128: 15,
    bool: 17,
}
```

For example a (h,w,c) image of 8-bit unsigned integers will have a rank of 3, a shape of [h,w,c] and a type of 3 (uint8).

## Examples

See [Examples](examples/README.md).


## Dependencies and relationships

Dependencies are declared in [`pyproject.toml`](pyproject.toml). Significant
relationships are:

| Dependency or relation | Purpose and scope |
| --- | --- |
| [Pydantic](https://github.com/pydantic/pydantic) 2.x | Required at runtime for the header and message models and for `ShivaBridge`. |
| [NumPy](https://github.com/numpy/numpy) | Required at runtime; tensors are numpy arrays. |
| [DeepDiff](https://github.com/seperman/deepdiff) | Required at runtime for comparing message metadata (`ShivaMessage.__eq__`). |
| [Loguru](https://github.com/Delgan/loguru) | Required at runtime for logging. |
| [Rich](https://github.com/Textualize/rich) | Declared runtime dependency; it is not imported by the package code in this repository. |
| pytest, pytest-asyncio, pytest-cov, ruff, pyrefly | Development only (`dev` extra): tests, linting/formatting and type checking. |
| Hatchling, build, Task | Packaging and automation tooling. |
| `requests`, `opencv-python-headless` | Used only by the REST connector example; see its [requirements](examples/connector_rest_shiva/requirements.txt). |

## Artifacts and releases

The root [artifact catalog](ARTIFACTS.yaml) declares one deliverable family: the
`eyecan-shiva` Python distribution, whose wheel and source distribution are
formats of the same family.

```bash
task wheel:build   # wheel and sdist into dist/
```

The [release workflow](.github/workflows/release.yml) runs the tests on pull
requests to `main` and publishes the build to PyPI. The version is set in
[`shiva/__about__.py`](shiva/__about__.py). When changing the package contents or
public interface, update the catalog and this README together.
