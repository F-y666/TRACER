from __future__ import annotations

import hashlib
from dataclasses import dataclass


def _co_prime_stride(length: int, requested_stride: int) -> int:
    if length <= 1:
        return 1
    stride = max(1, int(requested_stride))
    while True:
        if _gcd(stride, length) == 1:
            return int(stride)
        stride += 1


def _gcd(a: int, b: int) -> int:
    x = abs(int(a))
    y = abs(int(b))
    while y:
        x, y = y, x % y
    return int(max(1, x))


@dataclass
class InterleaveRecordV5:
    physical_order: int
    logical_symbol_index: int
    replica_index: int


@dataclass
class InterleavePlanV5:
    mode: str
    logical_symbol_count: int
    replicas: int
    stride: int
    offset: int
    records: list[InterleaveRecordV5]


def build_interleaver(
    *,
    logical_symbol_count: int,
    replicas: int,
    mode: str = "spread_far",
    key: bytes | None = None,
) -> InterleavePlanV5:
    if logical_symbol_count <= 0:
        raise ValueError("logical_symbol_count must be positive.")
    if replicas <= 0:
        raise ValueError("replicas must be positive.")

    normalized_mode = str(mode).strip().lower()
    if normalized_mode not in {"spread_far"}:
        raise ValueError("V5 interleave mode must be 'spread_far'.")

    digest = hashlib.sha256(bytes(key or b"") + b"|syncblock-interleave").digest()
    raw_stride = int.from_bytes(digest[:4], "big", signed=False)
    stride = _co_prime_stride(
        int(logical_symbol_count),
        max(1, int(raw_stride % max(1, logical_symbol_count))),
    )
    offset = int(int.from_bytes(digest[4:8], "big", signed=False) % int(logical_symbol_count))

    logical_order = [
        int((offset + (idx * stride)) % int(logical_symbol_count))
        for idx in range(int(logical_symbol_count))
    ]

    records: list[InterleaveRecordV5] = []
    for replica_index in range(int(replicas)):
        base_order = int(replica_index * logical_symbol_count)
        for local_order, logical_symbol_index in enumerate(logical_order):
            records.append(
                InterleaveRecordV5(
                    physical_order=int(base_order + local_order),
                    logical_symbol_index=int(logical_symbol_index),
                    replica_index=int(replica_index),
                )
            )

    records.sort(key=lambda item: int(item.physical_order))
    return InterleavePlanV5(
        mode=normalized_mode,
        logical_symbol_count=int(logical_symbol_count),
        replicas=int(replicas),
        stride=int(stride),
        offset=int(offset),
        records=records,
    )


def logical_to_physical_order(plan: InterleavePlanV5) -> dict[int, list[int]]:
    mapping: dict[int, list[int]] = {}
    for record in plan.records:
        mapping.setdefault(int(record.logical_symbol_index), []).append(int(record.physical_order))
    return {
        int(symbol_index): sorted(int(order) for order in orders)
        for symbol_index, orders in mapping.items()
    }


def group_replicas_by_symbol(records) -> dict[int, list]:
    grouped: dict[int, list] = {}
    for record in records:
        grouped.setdefault(int(record.logical_symbol_index), []).append(record)
    return grouped
