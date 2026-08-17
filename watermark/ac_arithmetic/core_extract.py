from __future__ import annotations

from typing import Any, Callable, Dict, List


def sliding_sync_extract(
    token_ids: List[int],
    decode_once: Callable[[List[int]], Dict[str, Any]],
    parse_frame: Callable[[str], Dict[str, Any]],
    max_start_tokens: int = 64,
    stride: int = 1,
    stop_on_first_valid: bool = True,
) -> Dict[str, Any]:
    """
    Try multiple token starts and pick the first/earliest CRC-valid frame.
    """
    if stride <= 0:
        raise ValueError("stride must be positive")
    if max_start_tokens < 0:
        raise ValueError("max_start_tokens must be non-negative")

    n = len(token_ids)
    if n == 0:
        decode = decode_once([])
        frame = parse_frame(decode["bitstring"])
        return {
            "selected_start": 0,
            "selected_decode": decode,
            "selected_frame": frame,
            "selected_reason": "empty_input",
            "attempts": [{
                "start": 0,
                "n_tokens": 0,
                "n_extracted_bits": int(decode.get("n_extracted_bits", 0)),
                "decode_error": decode.get("decode_error"),
                "num_candidates": int(frame.get("num_candidates", 0)),
                "has_valid_frame": bool(frame.get("best_valid") is not None),
            }],
        }

    max_start = min(int(max_start_tokens), n - 1)
    attempts: List[Dict[str, Any]] = []
    selected_valid: Dict[str, Any] | None = None
    selected_any: Dict[str, Any] | None = None

    for start in range(0, max_start + 1, stride):
        sub = token_ids[start:]
        decode = decode_once(sub)
        frame = parse_frame(decode["bitstring"])
        has_valid = bool(frame.get("best_valid") is not None)
        attempt = {
            "start": int(start),
            "n_tokens": int(len(sub)),
            "n_extracted_bits": int(decode.get("n_extracted_bits", 0)),
            "decode_error": decode.get("decode_error"),
            "num_candidates": int(frame.get("num_candidates", 0)),
            "has_valid_frame": has_valid,
            "status_counts": frame.get("status_counts", {}),
            "decode": decode,
            "frame": frame,
        }
        attempts.append(attempt)

        if has_valid and selected_valid is None:
            selected_valid = attempt
            if stop_on_first_valid:
                break

        if selected_any is None and frame.get("num_candidates", 0) > 0:
            selected_any = attempt

    if selected_valid is not None:
        return {
            "selected_start": int(selected_valid["start"]),
            "selected_decode": selected_valid["decode"],
            "selected_frame": selected_valid["frame"],
            "selected_reason": "first_valid_crc",
            "attempts": attempts,
        }

    if selected_any is not None:
        return {
            "selected_start": int(selected_any["start"]),
            "selected_decode": selected_any["decode"],
            "selected_frame": selected_any["frame"],
            "selected_reason": "first_candidate_no_valid_crc",
            "attempts": attempts,
        }

    # fallback to start 0 decode if no candidate anywhere
    first = attempts[0]
    return {
        "selected_start": int(first["start"]),
        "selected_decode": first["decode"],
        "selected_frame": first["frame"],
        "selected_reason": "no_candidate_any_start",
        "attempts": attempts,
    }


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


def search_best_frame_in_window(
    token_ids: List[int],
    decode_frame_from_start: Callable[[List[int], int], Dict[str, Any]],
    search_start: int,
    search_end: int,
    stride: int = 1,
    accept_attempt: Callable[[Dict[str, Any]], bool] | None = None,
    rank_attempt: Callable[[Dict[str, Any]], Any] | None = None,
) -> Dict[str, Any]:
    if stride <= 0:
        raise ValueError("stride must be positive")

    n = len(token_ids)
    if n == 0:
        selected = decode_frame_from_start([], 0)
        return {
            "selected_start": 0,
            "selected_attempt": selected,
            "selected_reason": "empty_input",
            "attempts": [selected],
        }

    lo = max(0, int(search_start))
    hi = min(int(search_end), n - 1)
    if lo > hi:
        lo = hi = max(0, min(n - 1, lo))

    attempts: List[Dict[str, Any]] = []
    best_attempt: Dict[str, Any] | None = None
    best_rank = None

    def _attempt_rank(attempt: Dict[str, Any]):
        if rank_attempt is not None:
            return rank_attempt(attempt)
        parsed = attempt.get("parsed_frame")
        frame_ok = int(bool(getattr(parsed, "frame_ok", False)))
        quality = float(getattr(parsed, "quality_score", 0.0) if parsed is not None else 0.0)
        return (frame_ok, quality, -int(attempt.get("start_token", 0)))

    for start in range(lo, hi + 1, stride):
        attempt = decode_frame_from_start(token_ids, int(start))
        attempts.append(attempt)

        if accept_attempt is not None and accept_attempt(attempt):
            return {
                "selected_start": int(attempt.get("start_token", 0)),
                "selected_attempt": attempt,
                "selected_reason": "early_accepted_attempt",
                "attempts": attempts,
            }

        current_rank = _attempt_rank(attempt)
        if best_attempt is None or current_rank > best_rank:
            best_attempt = attempt
            best_rank = current_rank

    if best_attempt is None:
        best_attempt = decode_frame_from_start(token_ids, lo)
        attempts.append(best_attempt)

    return {
        "selected_start": int(best_attempt.get("start_token", 0)),
        "selected_attempt": best_attempt,
        "selected_reason": "best_windowed_frame",
        "attempts": attempts,
    }
