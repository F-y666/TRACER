from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Callable


@dataclass
class AnchorCandidateV5:
    block_index: int
    logical_symbol_index: int
    replica_index: int
    start_token: int
    end_token: int
    match_count: int
    match_ratio: float
    longest_run: int
    score: float
    below_threshold: bool = False


@dataclass
class AnchorPathResultV5:
    selected_candidates: list[AnchorCandidateV5 | None]
    selected_candidate_indices: list[int | None]
    path_score: float


def build_anchor_pattern(
    *,
    key: bytes,
    logical_symbol_index: int,
    replica_index: int,
    anchor_length: int,
    bucket_count: int,
) -> list[int]:
    if anchor_length <= 0:
        raise ValueError("anchor_length must be positive.")
    if bucket_count <= 0:
        raise ValueError("bucket_count must be positive.")

    pattern: list[int] = []
    counter = 0
    while len(pattern) < int(anchor_length):
        payload = (
            b"syncblock-anchor|"
            + int(logical_symbol_index).to_bytes(4, "big", signed=False)
            + b"|"
            + int(replica_index).to_bytes(4, "big", signed=False)
            + b"|"
            + int(counter).to_bytes(4, "big", signed=False)
        )
        digest = hmac.new(bytes(key), payload, hashlib.sha256).digest()
        for byte in digest:
            pattern.append(int(byte % int(bucket_count)))
            if len(pattern) >= int(anchor_length):
                break
        counter += 1
    return [int(bucket) for bucket in pattern[: int(anchor_length)]]


def scan_anchor_candidates(
    *,
    token_ids: list[int],
    block_index: int,
    logical_symbol_index: int,
    replica_index: int,
    anchor_pattern: list[int],
    bucket_fn: Callable[..., int],
    min_match_ratio: float,
    candidate_topk: int,
    search_start: int | None = None,
    search_end: int | None = None,
) -> list[AnchorCandidateV5]:
    if candidate_topk <= 0:
        raise ValueError("candidate_topk must be positive.")
    if not (0.0 <= float(min_match_ratio) <= 1.0):
        raise ValueError("min_match_ratio must be in [0, 1].")
    if not anchor_pattern:
        return []

    anchor_length = int(len(anchor_pattern))
    start_min = int(max(0, 0 if search_start is None else int(search_start)))
    end_max = int(min(len(token_ids), len(token_ids) if search_end is None else int(search_end)))
    if end_max - start_min < anchor_length:
        return []

    candidates: list[AnchorCandidateV5] = []
    for start_token in range(start_min, end_max - anchor_length + 1):
        match_count = 0
        current_run = 0
        longest_run = 0
        for local_step, expected_bucket in enumerate(anchor_pattern):
            observed_bucket = int(
                bucket_fn(
                    token_id=int(token_ids[start_token + local_step]),
                    frame_idx=int(block_index),
                    local_step=int(local_step),
                )
            )
            if observed_bucket == int(expected_bucket):
                match_count += 1
                current_run += 1
                longest_run = max(longest_run, current_run)
            else:
                current_run = 0

        match_ratio = float(match_count / float(anchor_length))
        run_ratio = float(longest_run / float(anchor_length))
        score = float((0.70 * match_ratio) + (0.30 * run_ratio))
        candidates.append(
            AnchorCandidateV5(
                block_index=int(block_index),
                logical_symbol_index=int(logical_symbol_index),
                replica_index=int(replica_index),
                start_token=int(start_token),
                end_token=int(start_token + anchor_length),
                match_count=int(match_count),
                match_ratio=float(match_ratio),
                longest_run=int(longest_run),
                score=float(score),
                below_threshold=bool(match_ratio < float(min_match_ratio)),
            )
        )

    candidates.sort(
        key=lambda item: (
            0 if not bool(item.below_threshold) else 1,
            -float(item.score),
            -int(item.longest_run),
            -int(item.match_count),
            int(item.start_token),
        )
    )
    accepted = [item for item in candidates if not bool(item.below_threshold)]
    if accepted:
        return accepted[: int(candidate_topk)]
    return candidates[: int(candidate_topk)]


def select_anchor_path(
    candidate_groups: list[list[AnchorCandidateV5]],
) -> AnchorPathResultV5:
    if not candidate_groups:
        return AnchorPathResultV5(
            selected_candidates=[],
            selected_candidate_indices=[],
            path_score=0.0,
        )

    state_groups: list[list[tuple[int | None, AnchorCandidateV5 | None]]] = []
    for candidates in candidate_groups:
        group = [(None, None)]
        group.extend((int(index), candidate) for index, candidate in enumerate(candidates))
        state_groups.append(group)

    dp: list[dict[int, tuple[float, int | None]]] = []
    prev_group = state_groups[0]
    first_scores: dict[int, tuple[float, int | None]] = {}
    for state_index, (_, candidate) in enumerate(prev_group):
        if candidate is None:
            first_scores[state_index] = (0.0, None)
        else:
            penalty = 0.20 if bool(candidate.below_threshold) else 0.0
            first_scores[state_index] = (float(candidate.score) - penalty, None)
    dp.append(first_scores)

    for group_index in range(1, len(state_groups)):
        group = state_groups[group_index]
        prev_group = state_groups[group_index - 1]
        current_scores: dict[int, tuple[float, int | None]] = {}
        for state_index, (_, candidate) in enumerate(group):
            best_score = float("-inf")
            best_prev_state: int | None = None
            for prev_state_index, (_, prev_candidate) in enumerate(prev_group):
                prev_score = float(dp[group_index - 1][prev_state_index][0])
                transition_penalty = 0.0
                if candidate is not None and bool(candidate.below_threshold):
                    transition_penalty += 0.20
                if candidate is not None and prev_candidate is not None:
                    if int(candidate.start_token) < int(prev_candidate.end_token):
                        continue
                    gap = int(candidate.start_token) - int(prev_candidate.end_token)
                    transition_penalty += float(min(gap, 32) * 0.01)
                state_score = prev_score
                if candidate is not None:
                    state_score += float(candidate.score)
                state_score -= float(transition_penalty)
                if state_score > best_score:
                    best_score = float(state_score)
                    best_prev_state = int(prev_state_index)
            current_scores[state_index] = (float(best_score), best_prev_state)
        dp.append(current_scores)

    last_group = state_groups[-1]
    best_final_state = max(
        range(len(last_group)),
        key=lambda state_index: float(dp[-1][state_index][0]),
    )

    selected_candidates: list[AnchorCandidateV5 | None] = [None] * len(state_groups)
    selected_candidate_indices: list[int | None] = [None] * len(state_groups)
    cursor_state: int | None = int(best_final_state)
    for group_index in range(len(state_groups) - 1, -1, -1):
        if cursor_state is None:
            break
        candidate_index, candidate = state_groups[group_index][cursor_state]
        selected_candidate_indices[group_index] = candidate_index
        selected_candidates[group_index] = candidate
        _, prev_state = dp[group_index][cursor_state]
        cursor_state = prev_state

    return AnchorPathResultV5(
        selected_candidates=selected_candidates,
        selected_candidate_indices=selected_candidate_indices,
        path_score=float(dp[-1][best_final_state][0]),
    )
