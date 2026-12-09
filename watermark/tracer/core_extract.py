from __future__ import annotations

from typing import Any, Callable, Dict, List


def search_best_multiframe_start(
    token_ids: List[int],
    decode_from_start: Callable[[List[int], int], Dict[str, Any]],
    max_start_tokens: int = 64,
    stride: int = 1,
    prefer_start_zero: bool = True,
    start_from: int = 0,
    accept_attempt: Callable[[Dict[str, Any]], bool] | None = None,
    rank_attempt: Callable[[Dict[str, Any]], Any] | None = None,
) -> Dict[str, Any]:
    if stride <= 0:
        raise ValueError("stride must be positive")
    if max_start_tokens < 0:
        raise ValueError("max_start_tokens must be non-negative")

    n = len(token_ids)
    if n == 0:
        selected = decode_from_start([], 0)
        return {
            "selected_start": 0,
            "selected_attempt": selected,
            "selected_reason": "empty_input",
            "attempts": [selected],
        }

    max_start = min(int(max_start_tokens), n - 1)
    start_from = max(0, min(int(start_from), max_start))
    attempts: List[Dict[str, Any]] = []
    best_attempt: Dict[str, Any] | None = None
    best_rank = None

    def _attempt_rank(attempt: Dict[str, Any]):
        if rank_attempt is not None:
            return rank_attempt(attempt)
        score = float(attempt.get("score", 0.0))
        start = int(attempt.get("start_token", 0))
        return (score, 0 if prefer_start_zero and start == 0 else -start)

    for start in range(start_from, max_start + 1, stride):
        attempt = decode_from_start(token_ids[start:], int(start))
        attempts.append(attempt)
        if accept_attempt is not None and accept_attempt(attempt):
            return {
                "selected_start": int(attempt.get("start_token", 0)),
                "selected_attempt": attempt,
                "selected_reason": "early_accepted_attempt",
                "attempts": attempts,
            }

        current_rank = _attempt_rank(attempt)
        if best_attempt is None:
            best_attempt = attempt
            best_rank = current_rank
            continue

        if current_rank > best_rank:
            best_attempt = attempt
            best_rank = current_rank
            continue
        if current_rank == best_rank:
            best_start = int(best_attempt.get("start_token", 0))
            if prefer_start_zero and start == 0 and best_start != 0:
                best_attempt = attempt
                best_rank = current_rank
            elif int(start) < best_start:
                best_attempt = attempt
                best_rank = current_rank

    if best_attempt is None:
        best_attempt = decode_from_start(token_ids, 0)
        attempts.append(best_attempt)

    return {
        "selected_start": int(best_attempt.get("start_token", 0)),
        "selected_attempt": best_attempt,
        "selected_reason": "best_multiframe_score",
        "attempts": attempts,
    }
