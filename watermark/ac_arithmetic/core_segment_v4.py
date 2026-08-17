from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Any


def _int_to_bits(value: int, width: int) -> str:
    if width <= 0:
        return ""
    if value < 0 or value >= (1 << width):
        raise ValueError(f"value {value} cannot be represented in {width} bits.")
    return format(int(value), f"0{width}b")


@dataclass
class SegmentRecord:
    segment_index: int
    symbol_index: int
    symbol_value: int
    pilot_bits: str
    symbol_bits: str
    check_bits: str
    segment_bits: str
    replica_index: int = 0
    lane_index: int = 0


@dataclass
class ParsedSegment:
    segment_index: int
    symbol_index: int
    raw_bits: str
    pilot_bits: str | None
    symbol_bits: str | None
    symbol_value: int | None
    check_bits: str | None
    expected_pilot_bits: str | None
    expected_check_bits: str | None
    pilot_ok: bool
    pilot_match_bits: int
    pilot_match_rate: float
    check_ok: bool
    check_match_bits: int
    check_match_rate: float
    segment_ok: bool
    quality_score: float


@dataclass
class SegmentPathCandidate:
    segment_index: int
    candidate_index: int
    start_token: int
    next_cursor: int
    base_anchor: int
    local_score: float
    exact: bool
    metadata: dict[str, Any] | None = None


@dataclass
class SegmentPathResult:
    selected_candidate_indices: list[int]
    path_score: float


class SegmentCodecV4:
    def __init__(self, key: bytes, symbol_bits: int, pilot_bits: int, check_bits: int) -> None:
        self.key = bytes(key)
        self.symbol_bits = int(symbol_bits)
        self.pilot_bits = int(pilot_bits)
        self.check_bits = int(check_bits)
        if self.symbol_bits <= 0:
            raise ValueError("symbol_bits must be positive.")
        if self.pilot_bits <= 0:
            raise ValueError("pilot_bits must be positive.")
        if self.check_bits <= 0:
            raise ValueError("check_bits must be positive.")

    @property
    def segment_bit_length(self) -> int:
        return int(self.pilot_bits + self.symbol_bits + self.check_bits)

    def _expand_bits(
        self,
        domain: str,
        segment_index: int,
        symbol_index: int,
        extra_bits: str,
        width: int,
    ) -> str:
        if width <= 0:
            return ""
        out: list[str] = []
        counter = 0
        while len(out) < width:
            msg = (
                domain.encode("utf-8")
                + b"|"
                + int(segment_index).to_bytes(8, "big", signed=False)
                + b"|"
                + int(symbol_index).to_bytes(8, "big", signed=False)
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

    def compute_pilot_bits(self, segment_index: int) -> str:
        return self._expand_bits(
            "pilot",
            segment_index=int(segment_index),
            symbol_index=int(segment_index),
            extra_bits="",
            width=self.pilot_bits,
        )

    def compute_check_bits(self, segment_index: int, symbol_index: int, symbol_bits: str) -> str:
        normalized = str(symbol_bits).strip()
        if len(normalized) != self.symbol_bits or any(bit not in {"0", "1"} for bit in normalized):
            raise ValueError("symbol_bits must be a fixed-width bitstring.")
        return self._expand_bits(
            "check",
            segment_index=int(segment_index),
            symbol_index=int(symbol_index),
            extra_bits=normalized,
            width=self.check_bits,
        )

    def build_segment(
        self,
        segment_index: int,
        symbol_index: int,
        symbol_value: int,
        replica_index: int = 0,
        lane_index: int = 0,
    ) -> SegmentRecord:
        symbol_bits = _int_to_bits(int(symbol_value), self.symbol_bits)
        pilot_bits = self.compute_pilot_bits(segment_index=int(segment_index))
        check_bits = self.compute_check_bits(
            segment_index=int(segment_index),
            symbol_index=int(symbol_index),
            symbol_bits=symbol_bits,
        )
        return SegmentRecord(
            segment_index=int(segment_index),
            symbol_index=int(symbol_index),
            symbol_value=int(symbol_value),
            pilot_bits=pilot_bits,
            symbol_bits=symbol_bits,
            check_bits=check_bits,
            segment_bits=pilot_bits + symbol_bits + check_bits,
            replica_index=int(replica_index),
            lane_index=int(lane_index),
        )

    def parse_fixed_segment(self, segment_record: SegmentRecord, segment_bits: str) -> ParsedSegment:
        normalized = str(segment_bits).strip()
        if len(normalized) != self.segment_bit_length:
            raise ValueError(
                f"segment_bits must have length {self.segment_bit_length}, got {len(normalized)}."
            )
        p0 = self.pilot_bits
        p1 = p0 + self.symbol_bits
        observed_pilot_bits = normalized[:p0]
        observed_symbol_bits = normalized[p0:p1]
        observed_check_bits = normalized[p1:]
        expected_pilot_bits = self.compute_pilot_bits(segment_index=int(segment_record.segment_index))
        expected_check_bits = self.compute_check_bits(
            segment_index=int(segment_record.segment_index),
            symbol_index=int(segment_record.symbol_index),
            symbol_bits=observed_symbol_bits,
        )

        pilot_match_bits = sum(
            1 for observed, expected in zip(observed_pilot_bits, expected_pilot_bits) if observed == expected
        )
        check_match_bits = sum(
            1 for observed, expected in zip(observed_check_bits, expected_check_bits) if observed == expected
        )
        pilot_match_rate = float(pilot_match_bits / self.pilot_bits) if self.pilot_bits > 0 else 0.0
        check_match_rate = float(check_match_bits / self.check_bits) if self.check_bits > 0 else 0.0
        pilot_ok = bool(observed_pilot_bits == expected_pilot_bits)
        check_ok = bool(observed_check_bits == expected_check_bits)
        exact = bool(pilot_ok and check_ok)
        quality_score = (0.55 * pilot_match_rate) + (0.35 * check_match_rate) + (0.10 if exact else 0.0)
        return ParsedSegment(
            segment_index=int(segment_record.segment_index),
            symbol_index=int(segment_record.symbol_index),
            raw_bits=normalized,
            pilot_bits=observed_pilot_bits,
            symbol_bits=observed_symbol_bits,
            symbol_value=int(observed_symbol_bits, 2) if observed_symbol_bits != "" else None,
            check_bits=observed_check_bits,
            expected_pilot_bits=expected_pilot_bits,
            expected_check_bits=expected_check_bits,
            pilot_ok=pilot_ok,
            pilot_match_bits=int(pilot_match_bits),
            pilot_match_rate=float(pilot_match_rate),
            check_ok=check_ok,
            check_match_bits=int(check_match_bits),
            check_match_rate=float(check_match_rate),
            segment_ok=exact,
            quality_score=float(quality_score),
        )


def select_best_segment_path(
    candidate_groups: list[list[SegmentPathCandidate]],
    *,
    search_radius: int,
    offset_penalty: float,
    gap_penalty: float,
    overlap_penalty: float,
    exact_bonus: float = 0.0,
) -> SegmentPathResult:
    if not candidate_groups:
        return SegmentPathResult(selected_candidate_indices=[], path_score=0.0)

    normalized_radius = max(1.0, float(search_radius))
    dp_scores: list[list[float]] = []
    prev_choice: list[list[int | None]] = []

    for segment_index, group in enumerate(candidate_groups):
        if not group:
            raise ValueError(f"candidate_groups[{segment_index}] must not be empty.")
        dp_scores.append([float("-inf")] * len(group))
        prev_choice.append([None] * len(group))

    first_group = candidate_groups[0]
    for cand_idx, candidate in enumerate(first_group):
        init_penalty = float(offset_penalty) * (
            abs(float(candidate.start_token - candidate.base_anchor)) / normalized_radius
        )
        dp_scores[0][cand_idx] = float(
            candidate.local_score
            - init_penalty
            + (float(exact_bonus) if bool(candidate.exact) else 0.0)
        )

    for seg_idx in range(1, len(candidate_groups)):
        prev_group = candidate_groups[seg_idx - 1]
        curr_group = candidate_groups[seg_idx]
        for curr_idx, current in enumerate(curr_group):
            current_offset = float(current.start_token - current.base_anchor)
            for prev_idx, previous in enumerate(prev_group):
                if not (previous.start_token < current.start_token):
                    continue
                anchor_gap = max(1.0, float(current.base_anchor - previous.base_anchor))
                previous_offset = float(previous.start_token - previous.base_anchor)
                offset_jump = abs(current_offset - previous_offset) / normalized_radius
                actual_gap = float(current.start_token - previous.start_token)
                gap_dev = abs(actual_gap - anchor_gap) / anchor_gap
                overlap = max(0.0, float(previous.next_cursor - current.start_token))
                transition_penalty = (
                    (float(offset_penalty) * offset_jump)
                    + (float(gap_penalty) * gap_dev)
                    + (float(overlap_penalty) * overlap)
                )
                score = float(
                    dp_scores[seg_idx - 1][prev_idx]
                    + current.local_score
                    - transition_penalty
                    + (float(exact_bonus) if bool(current.exact) else 0.0)
                )
                if score > dp_scores[seg_idx][curr_idx]:
                    dp_scores[seg_idx][curr_idx] = score
                    prev_choice[seg_idx][curr_idx] = int(prev_idx)

    last_group_scores = dp_scores[-1]
    best_last_idx = max(range(len(last_group_scores)), key=lambda idx: last_group_scores[idx])
    best_score = float(last_group_scores[best_last_idx])
    selected: list[int] = [0] * len(candidate_groups)
    selected[-1] = int(best_last_idx)
    for seg_idx in range(len(candidate_groups) - 1, 0, -1):
        prev_idx = prev_choice[seg_idx][selected[seg_idx]]
        if prev_idx is None:
            prev_scores = dp_scores[seg_idx - 1]
            prev_idx = max(range(len(prev_scores)), key=lambda idx: prev_scores[idx])
        selected[seg_idx - 1] = int(prev_idx)

    return SegmentPathResult(
        selected_candidate_indices=selected,
        path_score=float(best_score),
    )
