---
type: Reference
title: Wire protocol
description: Byte layout, headers, dtype table, limits, and reserved namespaces.
tags: [protocol, serialization, tensors]
sources:
  - resource: ../../shiva/model.py
  - resource: ../../shiva/messages.py
  - resource: ../../examples/cpp_client/Shiva.hpp
  - resource: ../../tests/test_shiva.py
---

# Wire protocol

Read this before changing anything serialized. Other implementations exist, for
example [`Shiva.hpp`](../../examples/cpp_client/Shiva.hpp), and they cannot be
updated by a change here. The README explains the same format with figures;
the code in [`model.py`](../../shiva/model.py) and
[`messages.py`](../../shiva/messages.py) is authoritative.

## Message layout

All integers and tensor payloads are **big endian**. A message is the
concatenation of:

| Order | Chunk | Size |
| --- | --- | --- |
| 1 | Global header | 12 bytes |
| 2 | For each tensor: tensor header, shape, data | 2 bytes, 4 x rank bytes, product(shape) x itemsize bytes |
| 3 | Metadata (UTF-8 JSON) | `metadata_size` bytes; absent when the metadata dict is empty |
| 4 | Namespace (UTF-8) | `tail_string_size` bytes; absent when empty |

For example, an empty-metadata message with no tensors and namespace `x` is
`06420b01 00000000 00 01 55 aa 78`: magic number, `metadata_size` 0, zero tensors,
one namespace byte, two CRCs, then `x`.

## Global header

Struct format `!BBBBiBBBB`:

| Field | Type | Meaning |
| --- | --- | --- |
| magic number | 4 x uint8 | `(6, 66, 11, 1)`, a lock signal for byte streams. |
| `metadata_size` | int32 | Length in bytes of the metadata JSON. |
| `n_tensors` | uint8 | Number of tensors. |
| `tail_string_size` | uint8 | Length in bytes of the namespace. |
| CRC 1 | uint8 | Sum of the preceding values modulo 256. |
| CRC 2 | uint8 | Sum of all preceding values including CRC 1, modulo 256. |

The sum uses the numeric field values (the metadata length counts as a number,
not as its four bytes). Unpacking raises `ValueError` for a wrong CRC or magic
number; the receiver reports it as an error reply.

## Tensor chunks

Each tensor header is `!BB`: rank (uint8) and dtype id. The shape follows as
`rank` big-endian int32 values, then the raw data in C order.

| Id | dtype | Id | dtype |
| --- | --- | --- | --- |
| 0 | float16 | 10 | int64 |
| 1 | float32 | 11 | double (float64) |
| 3 | uint8 | 12 | longdouble |
| 4 | int8 | 13 | longlong |
| 5 | uint16 | 14 | complex64 |
| 6 | int16 | 15 | complex128 |
| 7 | uint32 | 17 | bool |
| 8 | int32 | | |
| 9 | uint64 | | |

Id `2` is not used for encoding: float64 is sent as `11`. The decoder still maps
`2` to float64 for older peers. Ids 12 and 13 depend on the platform's numpy
sizes, so avoid them for cross-platform exchange. Tensors are converted to big
endian when sent and back to native byte order by the receiving `receive_message`
methods (`ShivaMessage.parse` returns the data as received).

## Limits

The pydantic bounds on `GlobalHeader` are looser than the packed field widths.
The effective limits are:

- At most **255 tensors** (a `uint8`); packing 256 raises `struct.error`.
- A namespace of at most **255 bytes**.
- Metadata of at most **2^31 - 1 bytes**, because the size is a signed int32.
- Tensor rank at most 255.
- Metadata must be JSON-serializable. An empty dict is not sent at all.

## Reserved namespaces

Namespaces beginning with `!` (`ShivaConstants.RESERVED_PREFIX`) are reserved for
the library. `ShivaErrorMessage` uses `!error` with metadata
`{"type": <exception class name>, "message": <text>}`. Servers send it when a
callback or the receive path raises. Applications should not use the prefix for
their own commands.

## Conventions, not protocol

The `__tensors__` metadata key (`ShivaConstants.TENSORS_KEY`) conventionally
lists tensor names in order. Nothing validates it; the examples and
[`ShivaBridge`](using-shiva.md#pydantic-bridge) rely on it or on similar
placeholders by agreement between peers.
