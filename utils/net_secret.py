from __future__ import annotations

import hashlib
from typing import Any, Iterable, Mapping, Optional


DEFAULT_NET_SECRET_SEED = "markllm-net-secret"

NET_SECRET_LENGTH_KEYS = (
    "net_secret_bit_length",
    "net_payload_bit_length",
    "net_message_bit_length",
)

NET_SECRET_BITS_KEYS = (
    "net_secret_bits",
    "net_payload_bits",
    "net_message_bits",
)

NET_SECRET_SEED_KEYS = (
    "net_secret_seed",
    "net_payload_seed",
    "net_message_seed",
)


def get_net_secret_bit_length(cfg: Mapping[str, Any]) -> Optional[int]:
    """Return optional net secret bit length from config aliases."""
    for key in NET_SECRET_LENGTH_KEYS:
        if key in cfg and cfg.get(key) is not None:
            value = int(cfg.get(key))
            if value <= 0:
                raise ValueError(f"{key} must be a positive integer.")
            return value
    return None


def _coerce_bitstring(raw_bits: Any, field_name: str) -> str:
    if isinstance(raw_bits, str):
        bits = raw_bits.strip()
        if bits.startswith("0b"):
            bits = bits[2:]
    elif isinstance(raw_bits, Iterable):
        bits = "".join("1" if int(bit) else "0" for bit in raw_bits)
    else:
        raise TypeError(f"{field_name} must be a bitstring or a sequence of 0/1.")

    if bits == "":
        raise ValueError(f"{field_name} must not be empty.")
    if any(ch not in {"0", "1"} for ch in bits):
        raise ValueError(f"{field_name} must only contain 0/1.")
    return bits


def get_net_secret_seed(cfg: Mapping[str, Any]) -> str:
    for key in NET_SECRET_SEED_KEYS:
        if key in cfg and cfg.get(key) is not None:
            return str(cfg.get(key))
    return DEFAULT_NET_SECRET_SEED


def deterministic_bitstring(bit_length: int, seed: Any) -> str:
    """Generate a deterministic pseudorandom bitstring with exact length."""
    if bit_length <= 0:
        raise ValueError("bit_length must be positive.")

    seed_bytes = str(seed).encode("utf-8")
    out = []
    counter = 0
    while len(out) < bit_length:
        counter_bytes = int(counter).to_bytes(8, "big", signed=False)
        digest = hashlib.sha256(seed_bytes + b"|" + counter_bytes).digest()
        for byte in digest:
            for shift in range(7, -1, -1):
                out.append("1" if ((byte >> shift) & 1) else "0")
                if len(out) >= bit_length:
                    break
            if len(out) >= bit_length:
                break
        counter += 1
    return "".join(out)


def resolve_net_secret_bits(cfg: Mapping[str, Any], bit_length: int) -> str:
    """
    Resolve net secret bits from config.

    Priority:
    1) Explicit net_secret_bits aliases.
    2) Deterministic generation from net_secret_seed aliases.
    """
    if bit_length <= 0:
        raise ValueError("bit_length must be positive.")

    explicit = None
    explicit_key = None
    for key in NET_SECRET_BITS_KEYS:
        if key in cfg and cfg.get(key) is not None:
            explicit = cfg.get(key)
            explicit_key = key
            break

    if explicit is not None:
        bits = _coerce_bitstring(explicit, field_name=str(explicit_key))
        if len(bits) != bit_length:
            raise ValueError(
                f"{explicit_key} length ({len(bits)}) must equal net secret bit length ({bit_length})."
            )
        return bits

    seed = get_net_secret_seed(cfg)
    return deterministic_bitstring(bit_length=bit_length, seed=seed)


def largest_divisor_leq(value: int, upper_bound: int, min_divisor: int = 1) -> int:
    if value <= 0:
        raise ValueError("value must be positive.")
    if upper_bound <= 0:
        raise ValueError("upper_bound must be positive.")
    low = max(1, int(min_divisor))
    high = min(int(value), int(upper_bound))
    for divisor in range(high, low - 1, -1):
        if value % divisor == 0:
            return divisor
    return 1


def chunk_bitstring_to_ints(bits: str, chunk_size: int) -> list[int]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if len(bits) % chunk_size != 0:
        raise ValueError(
            f"bitstring length ({len(bits)}) must be divisible by chunk_size ({chunk_size})."
        )
    return [int(bits[i: i + chunk_size], 2) for i in range(0, len(bits), chunk_size)]

