---
type: Playbook
title: Using Shiva
description: Building servers, clients, and Pydantic-bridged messages, and the caveats of each.
tags: [usage, servers, clients, examples]
sources:
  - resource: ../../shiva/__init__.py
  - resource: ../../shiva/servers.py
  - resource: ../../shiva/clients.py
  - resource: ../../shiva/bridges.py
  - resource: ../../examples/README.md
  - resource: ../../examples/simple_client_server/server.py
  - resource: ../../examples/simple_client_server/client.py
  - resource: ../../examples/inference_server_demo/server.py
  - resource: ../../examples/connector_rest_shiva/server.py
  - resource: ../../examples/cpp_client/shiva_client.cpp
  - resource: ../../tests/test_shiva.py
---

# Using Shiva

Read [architecture](architecture.md) for the connection model and
[wire protocol](wire-protocol.md) for limits. Import everything from the top-level
`shiva` package.

## Choose a server

| Need | Use |
| --- | --- |
| Callback is `async` or awaits other I/O | `ShivaServerAsync`; `wait_for_connections` is a coroutine. |
| Callback is plain blocking code, or the host program is not asyncio | `ShivaServer`; one thread per connection. |

Both take `on_new_message_callback` (required) and optional `on_new_connection`
and `on_connection_lost` hooks that receive the peer address. Both bind
`0.0.0.0:6174` by default; pass `host`, `port`, and `forever=False` to return
control after the server starts listening. Always call `close()` (a coroutine for
the async server) when you started with `forever=False`.

Return a `ShivaMessage` from every callback invocation. Raising is allowed: the
client then receives an `!error` message instead of hanging.

## Write a client

Create `ShivaClientAsync.create_and_connect(host, port)` and await
`send_message(message, timeout=...)`. Requests on one connection must be
sequential; open several clients for concurrency. Pass a timeout, because the
default waits forever. Await `disconnect()` when done.

Dispatch on `response.namespace`, and check for `!error` first: its metadata holds
the remote exception's class name and text. The
[inference demo](../../examples/inference_server_demo/server.py) uses the namespace
as a command (`INFO`, `INFERENCE`, unknown commands answered with an error), and
the [simple client/server](../../examples/simple_client_server/server.py) shows
tensor naming through `__tensors__` and a counter round trip.

## Pydantic bridge

`ShivaBridge` is a Pydantic base class. `to_shiva_message(namespace)` puts scalar
values into the metadata and moves each numpy array into `tensors`, leaving a
`__tensor__<index>` placeholder; `from_shiva_message` reverses it and validates.
Nested models, mappings, and sequences are traversed recursively.

Caveats from the implementation:

- `None` is stored as the string `"null"` and any string equal to `"null"` comes
  back as `None`. Strings starting with `__tensor__` are interpreted as tensor
  references, so do not use such values as data.
- Only `int`, `float`, `str`, `bool`, `None`, mappings, sequences, and numpy
  arrays are supported; other types raise `ValueError`.
- `from_shiva_message` mutates the message's metadata dict while rebuilding.
  Copy the message first if you still need the original.

## Other languages and the REST connector

The [C++ client](../../examples/cpp_client/shiva_client.cpp) talks to a Python
server using the wire format only. The
[REST connector](../../examples/connector_rest_shiva/server.py) example adapts an
HTTP API to Shiva commands; its extra dependencies are in its `requirements.txt`.
Examples are demonstrations: they are not tested and are not part of the
distribution built from `pyproject.toml`, which includes only `shiva/**/*.py`.

## Testing your own handlers

[`tests/test_shiva.py`](../../tests/test_shiva.py) shows how to start a server with
`forever=False` on an `unused_tcp_port`, exercise it with the async client or a
raw socket, and close it. Follow that structure for application tests.
