---
type: Reference
title: Architecture
description: Modules, message flow, and the threaded and asyncio servers and client.
tags: [architecture, networking, asyncio]
sources:
  - resource: ../../shiva/__init__.py
  - resource: ../../shiva/model.py
  - resource: ../../shiva/messages.py
  - resource: ../../shiva/servers.py
  - resource: ../../shiva/clients.py
  - resource: ../../shiva/bridges.py
  - resource: ../../tests/test_shiva.py
---

# Architecture

Shiva is a transport library: it moves one request message to a server callback
and one response message back, over a TCP stream. It has no routing, schema,
authentication, persistence, or business logic; applications decide what the
namespace, metadata, and tensors mean. See the
[wire protocol](wire-protocol.md) for bytes and [using Shiva](using-shiva.md)
for application patterns.

## Modules

| Module | Responsibility |
| --- | --- |
| [`model.py`](../../shiva/model.py) | `ShivaConstants` (default port 6174, `__tensors__` key, `!` reserved prefix), `GlobalHeader` and `TensorHeader` (pack/unpack with CRC and magic-number checks), `TensorDataTypes`, `DataPackaging`. |
| [`messages.py`](../../shiva/messages.py) | `ShivaMessage` (metadata, tensors, namespace, sender) with `flush`/`parse` for bytes, blocking socket I/O, and asyncio stream I/O; `ShivaErrorMessage`. |
| [`servers.py`](../../shiva/servers.py) | `ShivaServer` (threads and blocking sockets) and `ShivaServerAsync` (asyncio). |
| [`clients.py`](../../shiva/clients.py) | `ShivaClientAsync`, the only client class. |
| [`bridges.py`](../../shiva/bridges.py) | `ShivaBridge`, a Pydantic base class converting models to and from messages. |
| [`__init__.py`](../../shiva/__init__.py) | The public import surface. Names not exported here are internal. |

`ShivaMessage` is the central type. All I/O is implemented as class methods on it
(`receive_message`, `send_message`, and their `_async` variants), so servers and
clients contain only connection management.

## Request/response flow

```text
client.send_message(request)
  -> server reads one message (header, tensors, metadata, namespace)
  -> server calls on_new_message_callback(request)
  -> callback returns the response message
  -> server writes the response; client's send_message returns it
```

The protocol is strictly alternating per connection: every request gets exactly
one response, and a client must read the response before sending the next
request. A server never pushes unsolicited messages.

If the callback raises, the server logs the error and replies with a
`ShivaErrorMessage` (namespace `!error`, metadata `type` and `message`), so the
client still receives one response. Header or CRC failures are handled the same
way. See [wire protocol](wire-protocol.md#reserved-namespaces).

## Threaded server

`ShivaServer.wait_for_connections(host, port, forever)` binds and listens with a
backlog of 1, then accepts connections. With `forever=True` it blocks the calling
thread; otherwise it accepts in a daemon thread and returns. Each accepted
connection gets a daemon thread that loops: read, call the callback, write. The
callback is synchronous, runs on that connection's thread, and runs concurrently
for different connections.

The server sets `message.sender` to the peer address before calling the callback.
`close()` shuts down and closes the listening socket and every tracked
connection, then joins the threads; it raises `RuntimeError` when the server was
never started.

A connection loop ends on an `OSError` (including a client disconnect), but the
cleanup and `break` live inside the `on_connection_lost` branch of the handler.
Pass `on_connection_lost` when connections come and go, otherwise the loop keeps
polling until the server is closed.

## Asyncio server

`ShivaServerAsync` uses `asyncio.start_server`. The callback is a coroutine, and
each connection is one task. `forever=True` awaits `serve_forever`; otherwise
`start_serving` returns once the server listens. `close()` cancels every
connection task, then closes the server. Each task closes its writer when it
ends, because since Python 3.12 `Server.wait_closed()` waits for connections to
close and would otherwise hang.

The async server does not set `message.sender`; the field stays empty on the
server side.

## Client

`ShivaClientAsync(host, port)` connects explicitly with `connect()` or through
`create_and_connect()` (default host `localhost`, port 6174). `send_message`
writes the request, awaits the response, and fills `sender` with the peer address.
Its `timeout` (seconds) applies to each read; `0`, the default, waits
indefinitely, and expiry raises `asyncio.TimeoutError`. Calling it before
connecting raises `ConnectionError`.

There is no synchronous client in the package. The
[C++ client example](../../examples/cpp_client/shiva_client.cpp) shows a client
written against the raw protocol.

## Logging

The library logs with `loguru`. The asyncio paths emit `DEBUG` records for every
header and payload size. Loguru's default sink prints them, so applications that
send many messages usually call `logger.disable("shiva")` or configure a level.
