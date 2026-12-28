"""Serialize many TensorBoard scalar events at once.

``SummaryWriter.add_scalar`` costs ~25 us per point (protobuf objects, a pickled
``multiprocessing.Queue`` and a pure-Python CRC), which adds up to seconds per rollout
when every real-env step logs every obs and action dim. Consecutive events of one tag
differ only in their step and value bytes, so a whole series is laid out as a byte
matrix, one record per row, and the checksums run over all rows together. The records
are byte-identical to tensorboardX's, except that a batch shares one wall time.
"""

import struct
from collections.abc import Sequence

import numpy as np


def _crc_table() -> np.ndarray:
    crc = np.arange(256, dtype=np.uint32)
    for _ in range(8):
        crc = np.where(crc & 1, (crc >> 1) ^ np.uint32(0x82F63B78), crc >> 1)
    return crc


_CRC_TABLE = _crc_table()


def masked_crc32c(rows: np.ndarray) -> np.ndarray:
    """TFRecord's masked CRC-32C of every row of a uint8 matrix ``(R, L)`` -> ``(R,)``."""
    crc = np.full(rows.shape[0], 0xFFFFFFFF, np.uint32)
    for column in rows.T:
        crc = _CRC_TABLE[(crc ^ column) & 0xFF] ^ (crc >> 8)
    crc = ~crc
    return ((crc >> 15) | (crc << 17)) + np.uint32(0xA282EAD8)


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _field(number: int, payload: bytes) -> bytes:
    """A length-delimited protobuf field."""
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _as_bytes(x: np.ndarray, dtype: str) -> np.ndarray:
    return x.astype(dtype)[:, None].view(np.uint8)


def _payloads(tag: str, steps: np.ndarray, values: np.ndarray, wall_time: float):
    """Serialized ``Event`` protos, ``(R, L)`` uint8. ``steps`` share a varint length."""
    n_step = 0 if steps[0] == 0 else len(_varint(int(steps[0])))  # proto3 omits 0
    step_bytes = np.empty((len(steps), n_step), np.uint8)
    for i in range(n_step):
        more = 0x80 if i < n_step - 1 else 0
        step_bytes[:, i] = (steps >> (7 * i)) & 0x7F | more
    # Summary.Value{tag = 1, simple_value = 2} in Summary.value = 1 in Event.summary = 5
    value = _field(1, tag.encode()) + b"\x15" + bytes(4)
    summary = _field(5, _field(1, value))[:-4]
    head = b"\x09" + struct.pack("<d", wall_time) + (b"\x10" if n_step else b"")

    def tile(b: bytes) -> np.ndarray:
        return np.broadcast_to(np.frombuffer(b, np.uint8), (len(steps), len(b)))

    return np.concatenate(
        [tile(head), step_bytes, tile(summary), _as_bytes(values, "<f4")], axis=1
    )


def scalar_records(
    series: Sequence[tuple[str, np.ndarray]], start_step: int, wall_time: float
) -> bytes:
    """TFRecords of ``add_scalar(tag, values[t], start_step + t)`` for every series in
    order. All series have the same length; tags must already be valid TensorBoard names."""
    steps = np.arange(start_step, start_step + len(series[0][1]), dtype=np.int64)
    if not len(steps):
        return b""
    # Runs of steps with equal varint length (0 has none) serialize to equal widths.
    edges = [
        e for e in (1, *(1 << 7 * i for i in range(1, 9))) if steps[0] < e <= steps[-1]
    ]
    runs = np.split(np.arange(len(steps)), [e - start_step for e in edges])
    blocks = [
        _payloads(tag, steps[run], np.asarray(values)[run], wall_time)
        for tag, values in series
        for run in runs
    ]
    # Checksum equal-width blocks together: one pass over the columns per width.
    checksums: list = [None] * len(blocks)
    for width in {b.shape[1] for b in blocks}:
        same = [i for i, b in enumerate(blocks) if b.shape[1] == width]
        crc = masked_crc32c(np.concatenate([blocks[i] for i in same]))
        splits = np.cumsum([len(blocks[i]) for i in same])[:-1]
        for i, part in zip(same, np.split(crc, splits), strict=True):
            checksums[i] = part
    out = []
    for block, crc in zip(blocks, checksums, strict=True):
        length = np.frombuffer(struct.pack("<Q", block.shape[1]), np.uint8)[None]
        header = np.concatenate(
            [length, _as_bytes(masked_crc32c(length), "<u4")], axis=1
        )
        header = np.broadcast_to(header, (len(block), header.shape[1]))
        out.append(
            np.concatenate([header, block, _as_bytes(crc, "<u4")], axis=1).tobytes()
        )
    return b"".join(out)
