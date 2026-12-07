from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass


def _bits_to_bitstring(bits: list[int] | tuple[int, ...]) -> str:
    return "".join("1" if int(bit) else "0" for bit in bits)


def _int_to_bits(value: int, width: int) -> str:
    if width <= 0:
        return ""
    if value < 0 or value >= (1 << width):
        raise ValueError(f"value {value} cannot be represented in {width} bits.")
    return format(int(value), f"0{width}b")


@dataclass
class FrameLayout:
    frame_count: int
    frame_index_bits: int
    frame_data_bits: int
    frame_sync_bits: int
    frame_tag_bits: int
    frame_total_bits: int


@dataclass
class FrameRecord:
    frame_index: int
    sync_bits: str
    idx_bits: str
    data_bits: str
    tag_bits: str
    frame_bits: str


@dataclass
class ParsedFrame:
    frame_index: int | None
    data_bits: str | None
    sync_ok: bool
    idx_ok: bool
    tag_ok: bool
    frame_ok: bool
    raw_bits: str
    sync_match_bits: int
    sync_match_rate: float
    tag_match_bits: int
    tag_match_rate: float
    expected_sync_bits: str | None
    expected_tag_bits: str | None
    quality_score: float


class FrameCodecV2:
    def __init__(self, key: bytes, layout: FrameLayout) -> None:
        self.key = bytes(key)
        self.layout = layout

    def _expand_bits(self, domain: str, frame_index: int, extra_bits: str, width: int) -> str:
        if width <= 0:
            return ""
        out: list[str] = []
        counter = 0
        while len(out) < width:
            msg = (
                domain.encode("utf-8")
                + b"|"
                + int(frame_index).to_bytes(8, "big", signed=False)
                + b"|"
                + extra_bits.encode("ascii")
                + b"|"
                + int(counter).to_bytes(4, "big", signed=False)
            )
            digest = hmac.new(self.key, msg, hashlib.sha256).digest()
            for byte in digest:
                for shift in range(7, -1, -1):
                    out.append("1" if ((byte >> shift) & 1) else "0")
                    if len(out) >= width:
                        break
                if len(out) >= width:
                    break
            counter += 1
        return "".join(out[:width])

    def build_frame(self, frame_index: int, data_bits: str) -> FrameRecord:
        if len(data_bits) != self.layout.frame_data_bits:
            raise ValueError(
                f"data_bits must have length {self.layout.frame_data_bits}, got {len(data_bits)}."
            )
        if frame_index < 0 or frame_index >= self.layout.frame_count:
            raise ValueError(f"frame_index={frame_index} out of range.")

        idx_bits = _int_to_bits(frame_index, self.layout.frame_index_bits)
        sync_bits = self._expand_bits("sync", frame_index, idx_bits, self.layout.frame_sync_bits)
        tag_bits = self._expand_bits("tag", frame_index, idx_bits + data_bits, self.layout.frame_tag_bits)
        frame_bits = sync_bits + idx_bits + data_bits + tag_bits
        return FrameRecord(
            frame_index=int(frame_index),
            sync_bits=sync_bits,
            idx_bits=idx_bits,
            data_bits=data_bits,
            tag_bits=tag_bits,
            frame_bits=frame_bits,
        )

    def build_all_frames(self, data_chunks: list[str]) -> list[FrameRecord]:
        if len(data_chunks) != self.layout.frame_count:
            raise ValueError(
                f"data_chunks length ({len(data_chunks)}) must equal frame_count ({self.layout.frame_count})."
            )
        return [self.build_frame(frame_index=idx, data_bits=chunk) for idx, chunk in enumerate(data_chunks)]

    def parse_fixed_frame(self, frame_bits: str) -> ParsedFrame:
        if len(frame_bits) != self.layout.frame_total_bits:
            raise ValueError(
                f"frame_bits must have length {self.layout.frame_total_bits}, got {len(frame_bits)}."
            )

        p0 = 0
        p1 = p0 + self.layout.frame_sync_bits
        p2 = p1 + self.layout.frame_index_bits
        p3 = p2 + self.layout.frame_data_bits
        sync_bits = frame_bits[p0:p1]
        idx_bits = frame_bits[p1:p2]
        data_bits = frame_bits[p2:p3]
        tag_bits = frame_bits[p3:]

        frame_index = int(idx_bits, 2) if idx_bits else 0
        idx_ok = 0 <= frame_index < self.layout.frame_count

        expected_sync_bits = None
        expected_tag_bits = None
        sync_match_bits = 0
        tag_match_bits = 0
        sync_match_rate = 0.0
        tag_match_rate = 0.0
        sync_ok = False
        tag_ok = False

        if idx_ok:
            expected_sync_bits = self._expand_bits("sync", frame_index, idx_bits, self.layout.frame_sync_bits)
            expected_tag_bits = self._expand_bits("tag", frame_index, idx_bits + data_bits, self.layout.frame_tag_bits)
            sync_match_bits = sum(1 for obs, exp in zip(sync_bits, expected_sync_bits) if obs == exp)
            tag_match_bits = sum(1 for obs, exp in zip(tag_bits, expected_tag_bits) if obs == exp)
            sync_match_rate = float(sync_match_bits / self.layout.frame_sync_bits) if self.layout.frame_sync_bits > 0 else 0.0
            tag_match_rate = float(tag_match_bits / self.layout.frame_tag_bits) if self.layout.frame_tag_bits > 0 else 0.0
            sync_ok = bool(sync_bits == expected_sync_bits)
            tag_ok = bool(tag_bits == expected_tag_bits)

        quality_score = 0.0
        if idx_ok:
            quality_score = (0.4 * sync_match_rate) + 0.2 + (0.4 * tag_match_rate)

        return ParsedFrame(
            frame_index=int(frame_index) if idx_ok else None,
            data_bits=data_bits if idx_ok else None,
            sync_ok=sync_ok,
            idx_ok=idx_ok,
            tag_ok=tag_ok,
            frame_ok=bool(idx_ok and sync_ok and tag_ok),
            raw_bits=frame_bits,
            sync_match_bits=int(sync_match_bits),
            sync_match_rate=float(sync_match_rate),
            tag_match_bits=int(tag_match_bits),
            tag_match_rate=float(tag_match_rate),
            expected_sync_bits=expected_sync_bits,
            expected_tag_bits=expected_tag_bits,
            quality_score=float(quality_score),
        )
