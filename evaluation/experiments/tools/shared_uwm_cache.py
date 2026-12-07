"""Pure-Python protocol and storage helpers for shared UWM continuations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_MISSING = object()


def _protocol_differences(expected: Any, actual: Any, path: str = "") -> list[str]:
    """Return bounded, value-safe protocol differences for diagnostics."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        differences: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            child = f"{path}.{key}" if path else str(key)
            differences.extend(
                _protocol_differences(
                    expected[key] if key in expected else _MISSING,
                    actual[key] if key in actual else _MISSING,
                    child,
                )
            )
            if len(differences) >= 12:
                return differences[:12]
        return differences
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}.length expected={len(expected)!r} actual={len(actual)!r}"]
        # Do not print prompt digests or any potentially identifying content.
        if path.endswith("prompt_digests"):
            return [] if expected == actual else [f"{path} differs"]
        return [] if expected == actual else [f"{path} differs"]
    if expected is _MISSING or actual is _MISSING or expected != actual:
        expected_value = "<missing>" if expected is _MISSING else repr(expected)
        actual_value = "<missing>" if actual is _MISSING else repr(actual)
        return [f"{path} expected={expected_value} actual={actual_value}"]
    return []


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_protocol(*, model_path: str, data_path: str, dataset: str,
                   prompts: list[str], seed: str, max_new_tokens: int,
                   temperature: float, generation_kwargs: dict[str, Any]) -> dict[str, Any]:
    prompt_bytes = json.dumps(prompts, ensure_ascii=False, separators=(",", ":")).encode()
    return {
        "protocol": "ans-shared-uwm-v1",
        "model_path": str(Path(model_path).resolve()),
        "model_identifier": Path(model_path).name,
        "dataset": str(dataset),
        "data_path": str(Path(data_path).resolve()),
        "data_sha256": sha256_file(data_path),
        "sample_count": len(prompts),
        "sample_ids": list(range(len(prompts))),
        "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "prompt_digests": [hashlib.sha256(prompt.encode()).hexdigest() for prompt in prompts],
        "secret_seed_context": str(seed),
        "sampling_seed_controlled": False,
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "generation_kwargs": generation_kwargs,
    }


def load_cache(path: str, expected: dict[str, Any]) -> dict[int, str]:
    cache_path = Path(path)
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read shared UWM cache: {cache_path}") from exc
    if cache.get("protocol") != expected.get("protocol") or cache.get("manifest") != expected:
        differences = _protocol_differences(expected, cache.get("manifest"))
        detail = "; ".join(differences[:12]) or "top-level protocol"
        raise ValueError(
            f"Shared UWM cache generation/data protocol mismatch: {detail}"
        )
    rows = cache.get("records")
    if not isinstance(rows, list) or len(rows) != expected["sample_count"]:
        raise ValueError("Shared UWM cache sample count mismatch.")
    result: dict[int, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Shared UWM cache record is malformed.")
        sample_id = int(row.get("sample_id", -1))
        if sample_id not in expected["sample_ids"] or sample_id in result:
            raise ValueError("Shared UWM cache sample ids are invalid or duplicated.")
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("unwatermarked_text"), str):
            raise ValueError("Shared UWM cache record text is malformed.")
        expected_digest = expected.get("prompt_digests", [])[sample_id]
        if hashlib.sha256(row["prompt"].encode()).hexdigest() != expected_digest:
            raise ValueError("Shared UWM cache prompt order/content mismatch.")
        result[sample_id] = row["unwatermarked_text"]
    if sorted(result) != expected["sample_ids"]:
        raise ValueError("Shared UWM cache does not contain every sample in order.")
    return result


def write_cache(path: str, manifest: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    serialized = json.dumps(
        {"protocol": manifest["protocol"], "manifest": manifest, "records": rows},
        ensure_ascii=False, indent=2,
    ) + "\n"
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialized, encoding="utf-8")
    return hashlib.sha256(serialized.encode()).hexdigest()
