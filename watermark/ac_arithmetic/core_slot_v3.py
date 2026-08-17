from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass


def _int_to_bits(value: int, width: int) -> str:
    if width <= 0:
        return ""
    if value < 0 or value >= (1 << width):
        raise ValueError(f"value {value} cannot be represented in {width} bits.")
    return format(int(value), f"0{width}b")


@dataclass
class SlotRecord:
    slot_id: int
    symbol_index: int
    replica_index: int
    symbol_value: int
    symbol_bits: str
    tag_bits: str
    slot_bits: str


@dataclass
class ParsedSlot:
    slot_id: int
    symbol_index: int
    replica_index: int
    raw_bits: str
    symbol_bits: str | None
    symbol_value: int | None
    tag_bits: str | None
    expected_tag_bits: str | None
    tag_ok: bool
    tag_match_bits: int
    tag_match_rate: float
    slot_ok: bool
    quality_score: float


class SlotCodecV3:
    def __init__(self, key: bytes, symbol_bits: int, tag_bits: int) -> None:
        self.key = bytes(key)
        self.symbol_bits = int(symbol_bits)
        self.tag_bits = int(tag_bits)
        if self.symbol_bits <= 0:
            raise ValueError("symbol_bits must be positive.")
        if self.tag_bits <= 0:
            raise ValueError("tag_bits must be positive.")

    @property
    def slot_bit_length(self) -> int:
        return int(self.symbol_bits + self.tag_bits)

    def compute_tag_bits(self, slot_id: int, symbol_bits: str) -> str:
        normalized = str(symbol_bits).strip()
        if len(normalized) != self.symbol_bits or any(bit not in {"0", "1"} for bit in normalized):
            raise ValueError("symbol_bits must be a fixed-width bitstring.")
        payload = (
            int(slot_id).to_bytes(8, "big", signed=False)
            + b"|"
            + normalized.encode("ascii")
        )
        digest = hmac.new(self.key, payload, hashlib.sha256).digest()
        out: list[str] = []
        for byte in digest:
            for shift in range(7, -1, -1):
                out.append("1" if ((byte >> shift) & 1) else "0")
                if len(out) >= self.tag_bits:
                    return "".join(out)
        return "".join(out[: self.tag_bits])

    def build_slot(
        self,
        slot_id: int,
        symbol_index: int,
        replica_index: int,
        symbol_value: int,
    ) -> SlotRecord:
        symbol_bits = _int_to_bits(int(symbol_value), self.symbol_bits)
        tag_bits = self.compute_tag_bits(slot_id=slot_id, symbol_bits=symbol_bits)
        return SlotRecord(
            slot_id=int(slot_id),
            symbol_index=int(symbol_index),
            replica_index=int(replica_index),
            symbol_value=int(symbol_value),
            symbol_bits=symbol_bits,
            tag_bits=tag_bits,
            slot_bits=symbol_bits + tag_bits,
        )

    def parse_fixed_slot(self, slot_record: SlotRecord, slot_bits: str) -> ParsedSlot:
        normalized = str(slot_bits).strip()
        if len(normalized) != self.slot_bit_length:
            raise ValueError(
                f"slot_bits must have length {self.slot_bit_length}, got {len(normalized)}."
            )
        observed_symbol_bits = normalized[: self.symbol_bits]
        observed_tag_bits = normalized[self.symbol_bits :]
        expected_tag_bits = self.compute_tag_bits(
            slot_id=slot_record.slot_id,
            symbol_bits=observed_symbol_bits,
        )
        tag_match_bits = sum(
            1 for observed, expected in zip(observed_tag_bits, expected_tag_bits) if observed == expected
        )
        tag_match_rate = float(tag_match_bits / self.tag_bits) if self.tag_bits > 0 else 0.0
        tag_ok = bool(observed_tag_bits == expected_tag_bits)
        quality_score = (0.2 + (0.8 * tag_match_rate)) if observed_symbol_bits != "" else 0.0
        return ParsedSlot(
            slot_id=int(slot_record.slot_id),
            symbol_index=int(slot_record.symbol_index),
            replica_index=int(slot_record.replica_index),
            raw_bits=normalized,
            symbol_bits=observed_symbol_bits,
            symbol_value=int(observed_symbol_bits, 2) if observed_symbol_bits != "" else None,
            tag_bits=observed_tag_bits,
            expected_tag_bits=expected_tag_bits,
            tag_ok=tag_ok,
            tag_match_bits=int(tag_match_bits),
            tag_match_rate=float(tag_match_rate),
            slot_ok=bool(tag_ok),
            quality_score=float(quality_score),
        )
