from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass


@dataclass
class LayoutStateV5:
    total_token_budget: int
    physical_block_count: int
    estimated_block_tokens: int
    key: bytes
    jitter_tokens: int
    min_gap_tokens: int


@dataclass
class LayoutGapPlanV5:
    block_index: int
    gap_tokens: int
    nominal_start: int
    nominal_center: int
    remaining_budget: int
    remaining_blocks: int
    available_plain_budget: int
    base_gap: int
    jitter: int


@dataclass
class NominalBlockWindowV5:
    block_index: int
    nominal_start: int
    nominal_center: int
    search_window_start: int
    search_window_end: int


def _clamp_int(value: int, lo: int, hi: int) -> int:
    return int(max(int(lo), min(int(value), int(hi))))


def _keyed_jitter(*, key: bytes, block_index: int, span: int) -> int:
    if span <= 0:
        return 0
    payload = b"syncblock-layout|" + int(block_index).to_bytes(4, "big", signed=False)
    digest = hmac.new(bytes(key), payload, hashlib.sha256).digest()
    raw = int.from_bytes(digest[:4], "big", signed=False)
    return int(raw % ((2 * int(span)) + 1)) - int(span)


def build_layout_state(
    *,
    total_token_budget: int,
    physical_block_count: int,
    estimated_block_tokens: int,
    key: bytes,
    jitter_tokens: int = 6,
    min_gap_tokens: int = 0,
) -> LayoutStateV5:
    if total_token_budget < 0:
        raise ValueError("total_token_budget must be non-negative.")
    if physical_block_count <= 0:
        raise ValueError("physical_block_count must be positive.")
    if estimated_block_tokens <= 0:
        raise ValueError("estimated_block_tokens must be positive.")
    if jitter_tokens < 0:
        raise ValueError("jitter_tokens must be non-negative.")
    if min_gap_tokens < 0:
        raise ValueError("min_gap_tokens must be non-negative.")
    return LayoutStateV5(
        total_token_budget=int(total_token_budget),
        physical_block_count=int(physical_block_count),
        estimated_block_tokens=int(estimated_block_tokens),
        key=bytes(key),
        jitter_tokens=int(jitter_tokens),
        min_gap_tokens=int(min_gap_tokens),
    )


def plan_next_gap(
    state: LayoutStateV5,
    *,
    block_index: int,
    current_position: int,
) -> LayoutGapPlanV5:
    if block_index < 0 or block_index >= int(state.physical_block_count):
        raise ValueError("block_index must be within the physical block range.")

    current_position = int(max(0, current_position))
    remaining_budget = int(max(0, int(state.total_token_budget) - current_position))
    remaining_blocks = int(int(state.physical_block_count) - int(block_index))
    reserved_for_blocks = int(remaining_blocks * int(state.estimated_block_tokens))
    available_plain_budget = int(max(0, remaining_budget - reserved_for_blocks))
    remaining_plain_slots = int(remaining_blocks + 1)
    base_gap = int(available_plain_budget // max(1, remaining_plain_slots))

    jitter_span = int(min(int(state.jitter_tokens), max(0, base_gap)))
    jitter = _keyed_jitter(key=state.key, block_index=int(block_index), span=int(jitter_span))
    gap_tokens = int(max(int(state.min_gap_tokens), base_gap + jitter))
    gap_tokens = _clamp_int(gap_tokens, 0, available_plain_budget)

    nominal_start = int(current_position + gap_tokens)
    nominal_center = int(nominal_start + max(0, int(state.estimated_block_tokens) // 2))
    return LayoutGapPlanV5(
        block_index=int(block_index),
        gap_tokens=int(gap_tokens),
        nominal_start=int(nominal_start),
        nominal_center=int(nominal_center),
        remaining_budget=int(remaining_budget),
        remaining_blocks=int(remaining_blocks),
        available_plain_budget=int(available_plain_budget),
        base_gap=int(base_gap),
        jitter=int(jitter),
    )


def finalize_tail_gap(
    state: LayoutStateV5,
    *,
    current_position: int,
) -> int:
    return int(max(0, int(state.total_token_budget) - int(current_position)))


def build_nominal_centers(
    *,
    total_token_budget: int,
    physical_block_count: int,
    estimated_block_tokens: int,
    key: bytes,
    search_radius: int,
    jitter_tokens: int = 6,
    min_gap_tokens: int = 0,
) -> list[NominalBlockWindowV5]:
    if search_radius < 0:
        raise ValueError("search_radius must be non-negative.")
    state = build_layout_state(
        total_token_budget=int(total_token_budget),
        physical_block_count=int(physical_block_count),
        estimated_block_tokens=int(estimated_block_tokens),
        key=bytes(key),
        jitter_tokens=int(jitter_tokens),
        min_gap_tokens=int(min_gap_tokens),
    )
    windows: list[NominalBlockWindowV5] = []
    cursor = 0
    for block_index in range(int(physical_block_count)):
        plan = plan_next_gap(state, block_index=int(block_index), current_position=int(cursor))
        start = int(plan.nominal_start)
        center = int(plan.nominal_center)
        windows.append(
            NominalBlockWindowV5(
                block_index=int(block_index),
                nominal_start=int(start),
                nominal_center=int(center),
                search_window_start=int(max(0, center - int(search_radius))),
                search_window_end=int(min(int(total_token_budget), center + int(search_radius) + 1)),
            )
        )
        cursor = int(start + int(estimated_block_tokens))
    return windows
