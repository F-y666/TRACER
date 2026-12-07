from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Any, Callable


def _int_to_bits(value: int, width: int) -> str:
    if width <= 0:
        return ""
    if value < 0 or value >= (1 << width):
        raise ValueError(f"value {value} cannot be represented in {width} bits.")
    return format(int(value), f"0{width}b")


@dataclass
class LogicalSymbolRecordV5:
    symbol_index: int
    symbol_value: int
    replica_block_indices: list[int]


@dataclass
class PhysicalBlockRecordV5:
    block_index: int
    logical_symbol_index: int
    replica_index: int
    symbol_value: int
    symbol_bits: str
    anchor_pattern: list[int]
    local_check_bits: str
    payload_bits: str
    planned_order: int
    anchor_length: int
    payload_bit_length: int


@dataclass
class BlockDecodeResultV5:
    block_index: int
    logical_symbol_index: int
    replica_index: int
    start_token: int
    next_cursor: int
    tokens_consumed: int
    raw_payload_bits: str
    symbol_bits: str
    symbol_value: int | None
    observed_check_bits: str
    expected_check_bits: str
    local_check_ok: bool
    exact: bool
    status: str
    decode_error: dict[str, Any] | None


@dataclass
class DetectedBlockResultV5:
    expected_block_index: int
    logical_symbol_index: int
    replica_index: int
    candidate_anchors: list[dict[str, Any]]
    selected_anchor: dict[str, Any] | None
    anchor_score: float
    block_decode: dict[str, Any] | None
    local_check_ok: bool
    final_status: str
    recovered_symbol_value: int | None


def build_block_local_check_bits(
    *,
    key: bytes,
    logical_symbol_index: int,
    replica_index: int,
    symbol_bits: str,
    local_check_bits: int,
    check_type: str = "hmac",
) -> str:
    if local_check_bits <= 0:
        return ""
    normalized_type = str(check_type).strip().lower()
    if normalized_type == "crc8":
        if int(local_check_bits) != 8:
            raise ValueError("CRC-8 local check requires local_check_bits=8.")
        payload = (
            int(logical_symbol_index).to_bytes(4, "big", signed=False)
            + int(replica_index).to_bytes(4, "big", signed=False)
            + int(str(symbol_bits), 2).to_bytes(max(1, (len(str(symbol_bits)) + 7) // 8), "big", signed=False)
        )
        crc = 0
        for byte in payload:
            crc ^= int(byte)
            for _ in range(8):
                if crc & 0x80:
                    crc = ((crc << 1) ^ 0x07) & 0xFF
                else:
                    crc = (crc << 1) & 0xFF
        return _int_to_bits(crc, 8)
    if normalized_type != "hmac":
        raise ValueError("local check type must be 'hmac' or 'crc8'.")
    payload = (
        b"syncblock-local-check|"
        + int(logical_symbol_index).to_bytes(4, "big", signed=False)
        + b"|"
        + int(replica_index).to_bytes(4, "big", signed=False)
        + b"|"
        + str(symbol_bits).encode("ascii")
    )
    digest = hmac.new(bytes(key), payload, hashlib.sha256).digest()
    out: list[str] = []
    for byte in digest:
        for shift in range(7, -1, -1):
            out.append("1" if ((byte >> shift) & 1) else "0")
            if len(out) >= int(local_check_bits):
                return "".join(out)
    return "".join(out[: int(local_check_bits)])


def encode_block_payload_bits(
    *,
    key: bytes,
    logical_symbol_index: int,
    replica_index: int,
    symbol_value: int,
    symbol_bits: int,
    local_check_bits: int,
    check_type: str = "hmac",
) -> dict[str, Any]:
    symbol_bitstring = _int_to_bits(int(symbol_value), int(symbol_bits))
    local_check_bitstring = build_block_local_check_bits(
        key=bytes(key),
        logical_symbol_index=int(logical_symbol_index),
        replica_index=int(replica_index),
        symbol_bits=symbol_bitstring,
        local_check_bits=int(local_check_bits),
        check_type=str(check_type),
    )
    return {
        "symbol_bits": str(symbol_bitstring),
        "local_check_bits": str(local_check_bitstring),
        "payload_bits": str(symbol_bitstring + local_check_bitstring),
    }


def verify_block_local_check(
    *,
    key: bytes,
    logical_symbol_index: int,
    replica_index: int,
    symbol_bits: str,
    observed_check_bits: str,
    check_type: str = "hmac",
) -> tuple[bool, str]:
    expected_check_bits = build_block_local_check_bits(
        key=bytes(key),
        logical_symbol_index=int(logical_symbol_index),
        replica_index=int(replica_index),
        symbol_bits=str(symbol_bits),
        local_check_bits=len(str(observed_check_bits)),
        check_type=str(check_type),
    )
    return bool(str(observed_check_bits) == expected_check_bits), str(expected_check_bits)


def decode_block_after_anchor(
    *,
    token_ids: list[int],
    start_cursor: int,
    block_record: PhysicalBlockRecordV5,
    bucket_count: int,
    ac_core,
    key: bytes,
    probs_fn: Callable[..., list[float]],
    decode_step_fn: Callable[..., tuple[tuple[int, int], str]],
    count_update_fn: Callable[..., tuple[int, list[int]]],
    bucket_fn: Callable[..., int],
    check_type: str = "hmac",
) -> BlockDecodeResultV5:
    counts = [0] * int(bucket_count)
    interval = (0, 1 << int(ac_core.precision_B))
    extracted_bits: list[str] = []
    extracted_count = 0
    cursor = int(start_cursor)
    local_step = 0
    payload_bits_len = int(block_record.payload_bit_length)
    decode_error: dict[str, Any] | None = None

    while cursor < len(token_ids) and extracted_count < payload_bits_len:
        tid = int(token_ids[cursor])
        probs = probs_fn(
            counts_prev=counts,
            t=int(local_step),
            progress_bits=int(extracted_count),
            total_bits=int(payload_bits_len),
            ac_core=ac_core,
        )
        observed_bucket = int(
            bucket_fn(
                token_id=int(tid),
                frame_idx=int(block_record.block_index),
                local_step=int(local_step),
            )
        )
        try:
            interval, bits_out = decode_step_fn(
                interval=interval,
                probs=probs,
                b_obs=int(observed_bucket),
                ac_core=ac_core,
            )
        except Exception as exc:
            decode_error = {
                "status": "ac_decode_step_failed",
                "block_index": int(block_record.block_index),
                "local_step": int(local_step),
                "token_id": int(tid),
                "bucket_obs": int(observed_bucket),
                "reason": str(exc),
            }
            break
        if bits_out:
            extracted_bits.append(bits_out)
            extracted_count += len(bits_out)
        if len(bits_out) > 0:
            _, counts = count_update_fn(
                counts_prev=counts,
                token_id=int(tid),
                frame_idx=int(block_record.block_index),
                local_step=int(local_step),
            )
        cursor += 1
        local_step += 1

    raw_payload_bits = "".join(extracted_bits)[:payload_bits_len]
    symbol_bits_len = len(str(block_record.symbol_bits))
    check_bits_len = len(str(block_record.local_check_bits))
    observed_symbol_bits = str(raw_payload_bits[:symbol_bits_len]).ljust(symbol_bits_len, "0")
    observed_check_bits = str(raw_payload_bits[symbol_bits_len : symbol_bits_len + check_bits_len]).ljust(
        check_bits_len,
        "0",
    )
    local_check_ok, expected_check_bits = verify_block_local_check(
        key=bytes(key),
        logical_symbol_index=int(block_record.logical_symbol_index),
        replica_index=int(block_record.replica_index),
        symbol_bits=str(observed_symbol_bits),
        observed_check_bits=str(observed_check_bits),
        check_type=str(check_type),
    )

    completed = bool(len(raw_payload_bits) >= payload_bits_len)
    exact = bool(completed and decode_error is None and local_check_ok)
    if exact:
        status = "exact"
    elif decode_error is not None:
        status = "erasure"
    elif not completed:
        status = "erasure"
    elif not local_check_ok:
        status = "erasure"
    else:
        status = "erasure"

    return BlockDecodeResultV5(
        block_index=int(block_record.block_index),
        logical_symbol_index=int(block_record.logical_symbol_index),
        replica_index=int(block_record.replica_index),
        start_token=int(start_cursor),
        next_cursor=int(cursor),
        tokens_consumed=int(local_step),
        raw_payload_bits=str(raw_payload_bits),
        symbol_bits=str(observed_symbol_bits),
        symbol_value=int(observed_symbol_bits, 2) if exact else None,
        observed_check_bits=str(observed_check_bits),
        expected_check_bits=str(expected_check_bits),
        local_check_ok=bool(local_check_ok),
        exact=bool(exact),
        status=str(status),
        decode_error=decode_error,
    )
