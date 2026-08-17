from __future__ import annotations

import contextlib
import io
import math
from dataclasses import dataclass
from typing import Any

from .core_block_v5 import (
    DetectedBlockResultV5,
    LogicalSymbolRecordV5,
    PhysicalBlockRecordV5,
    encode_block_payload_bits,
)
from .core_interleave_v5 import build_interleaver
from .core_outer_v3 import GF16OuterCodec, GF2mOuterCodec
from .core_segment_v4 import SegmentCodecV4, SegmentRecord
from .core_slot_v3 import SlotCodecV3, SlotRecord
from .core_sync_v5 import build_anchor_pattern


def _coerce_bitstring(bits: str | list[int] | tuple[int, ...]) -> str:
    if isinstance(bits, str):
        out = bits.strip()
        if out.startswith("0b"):
            out = out[2:]
    else:
        out = "".join("1" if int(bit) else "0" for bit in bits)
    if any(ch not in {"0", "1"} for ch in out):
        raise ValueError("bit payload must only contain 0/1.")
    return out


def _majority_bit(chunk: str) -> tuple[str, int]:
    ones = sum(1 for bit in chunk if bit == "1")
    zeros = len(chunk) - ones
    if ones >= zeros:
        return "1", zeros
    return "0", ones


def _co_prime_stride(length: int, requested_stride: int) -> int:
    if length <= 1:
        return 1
    stride = max(1, int(requested_stride))
    while math.gcd(stride, length) != 1:
        stride += 1
    return stride


def _build_permutation(length: int, stride: int) -> list[int]:
    if length <= 1:
        return list(range(length))
    effective_stride = _co_prime_stride(length, stride)
    return [(idx * effective_stride) % length for idx in range(length)]


def _hamming_distance(a: str, b: str) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def _bits_to_symbols(bits: str, symbol_bits: int) -> list[int]:
    if symbol_bits <= 0:
        raise ValueError("symbol_bits must be positive.")
    if len(bits) % symbol_bits != 0:
        raise ValueError("bitstring length must be a multiple of symbol_bits.")
    if bits == "":
        return []
    return [
        int(bits[idx: idx + symbol_bits], 2)
        for idx in range(0, len(bits), symbol_bits)
    ]


def _symbols_to_bits(symbols: list[int], symbol_bits: int) -> str:
    if symbol_bits <= 0:
        raise ValueError("symbol_bits must be positive.")
    return "".join(format(int(symbol), f"0{symbol_bits}b") for symbol in symbols)


def _normalize_payload_symbol_sequence_length(
    symbols,
    expected_length: int,
    *,
    context: str,
) -> list[int]:
    normalized = [int(symbol) for symbol in symbols]
    if expected_length <= 0:
        return normalized
    if len(normalized) == expected_length:
        return normalized
    if len(normalized) < expected_length:
        return normalized + ([0] * (expected_length - len(normalized)))

    extra = len(normalized) - expected_length
    if all(int(symbol) == 0 for symbol in normalized[-extra:]):
        return normalized[:expected_length]
    raise RuntimeError(
        f"{context} returned {len(normalized)} symbols, expected {expected_length}."
    )


def _payload_bits_to_rs_symbols(bits: str, symbol_bits: int) -> list[int]:
    if symbol_bits <= 0:
        raise ValueError("symbol_bits must be positive.")
    if len(bits) % symbol_bits != 0:
        raise ValueError("bitstring length must be a multiple of symbol_bits.")
    if bits == "":
        return []

    value = int(bits, 2)
    mask = (1 << symbol_bits) - 1
    symbol_count = len(bits) // symbol_bits
    return [
        int((value >> (symbol_bits * idx)) & mask)
        for idx in range(symbol_count)
    ]


def _rs_payload_symbols_to_bits(symbols: list[int], symbol_bits: int) -> str:
    if symbol_bits <= 0:
        raise ValueError("symbol_bits must be positive.")
    if len(symbols) == 0:
        return ""

    total_value = 0
    for idx, symbol in enumerate(symbols):
        total_value |= int(symbol) << (symbol_bits * idx)
    total_width = len(symbols) * symbol_bits
    return format(int(total_value), f"0{total_width}b")


def _choose_rs_symbol_params(
    net_secret_bit_length: int,
    preferred_symbol_bits: int,
    max_symbol_bits: int,
    redundancy_ratio: float,
    min_parity_symbols: int,
) -> tuple[int, int, int]:
    if net_secret_bit_length <= 0:
        raise ValueError("net_secret_bit_length must be positive.")
    if preferred_symbol_bits <= 0:
        raise ValueError("preferred_symbol_bits must be positive.")
    if max_symbol_bits <= 0:
        raise ValueError("max_symbol_bits must be positive.")
    if redundancy_ratio < 1.0:
        raise ValueError("redundancy_ratio must be >= 1.0.")
    if min_parity_symbols < 0:
        raise ValueError("min_parity_symbols must be >= 0.")

    preferred_symbol_bits = max(1, min(int(preferred_symbol_bits), int(max_symbol_bits)))
    candidates: list[tuple[int, int, int, int, int, int]] = []

    for symbol_bits in range(1, int(max_symbol_bits) + 1):
        payload_symbols = int(math.ceil(int(net_secret_bit_length) / float(symbol_bits)))
        payload_bitwidth = int(payload_symbols * symbol_bits)
        pad_bits = int(payload_bitwidth - int(net_secret_bit_length))
        codeword_symbols = max(
            int(payload_symbols) + int(min_parity_symbols),
            int(math.ceil(float(payload_symbols) * float(redundancy_ratio))),
        )
        field_max_n = (2 ** int(symbol_bits)) - 1
        if int(codeword_symbols) > int(field_max_n):
            continue
        candidates.append(
            (
                int(pad_bits),
                int(codeword_symbols * symbol_bits),
                abs(int(symbol_bits) - int(preferred_symbol_bits)),
                int(symbol_bits),
                int(payload_symbols),
                int(codeword_symbols),
            )
        )

    if not candidates:
        raise ValueError(
            "Cannot find valid Reed-Solomon symbol parameters under current constraints."
        )

    candidates.sort()
    _, _, _, symbol_bits, payload_symbols, codeword_symbols = candidates[0]
    return int(symbol_bits), int(payload_symbols), int(codeword_symbols)


def _import_generalized_rs():
    try:
        from generalizedReedSolomon.generalizedreedsolo import Generalized_Reed_Solomon
    except Exception as exc:  # pragma: no cover - depends on optional runtime dependency.
        return None, str(exc)
    return Generalized_Reed_Solomon, None


def _run_silently(fn, *args, **kwargs):
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        return fn(*args, **kwargs)


@dataclass
class PayloadPlan:
    variant: str
    profile: str
    net_bits: str
    coded_bits: str
    interleaved_bits: str
    base_frame_data_chunks: list[str]
    replica_frame_data_chunks: list[list[str]]
    frame_data_chunks: list[str]
    replica_count: int
    message_frame_count: int
    frame_count: int
    frame_data_bits: int
    frame_index_bits: int
    pad_bits: int
    ecc_meta: dict[str, Any]
    interleave_meta: dict[str, Any]
    strategy_meta: dict[str, Any]
    unit_kind: str = "frame"
    slot_records: list[SlotRecord] | None = None
    slot_count: int = 0
    slot_bit_length: int = 0
    slot_symbol_bits: int = 0
    slot_tag_bits: int = 0
    slot_replicas: int = 0
    symbol_count: int = 0
    segment_records: list[SegmentRecord] | None = None
    segment_count: int = 0
    segment_bit_length: int = 0
    segment_symbol_bits: int = 0
    segment_pilot_bits: int = 0
    segment_check_bits: int = 0
    segment_replicas: int = 0
    outer_code_meta: dict[str, Any] | None = None
    logical_symbol_records: list[LogicalSymbolRecordV5] | None = None
    physical_block_records: list[PhysicalBlockRecordV5] | None = None
    block_count: int = 0
    block_anchor_length: int = 0
    block_payload_bit_length: int = 0
    block_symbol_bits: int = 0
    block_local_check_bits: int = 0
    block_replicas: int = 0


@dataclass
class DecodedPayloadResult:
    recovered_net_bits: str | None
    recovered_coded_bits: str
    recovered_interleaved_bits: str
    ecc_ok: bool
    ecc_residual: float
    ecc_status: str
    frame_data_coverage: float
    selected_replica_index: int | None = None
    replica_results: list[dict[str, Any]] | None = None
    slot_exact_count: int = 0
    segment_exact_count: int = 0
    segment_soft_count: int = 0
    symbol_observed_count: int = 0
    symbol_agree_count: int = 0
    symbol_conflict_count: int = 0
    logical_exact_count: int = 0
    logical_soft_agree_count: int = 0
    structure_score: float = 0.0
    exact_block_count: int = 0
    erasure_block_count: int = 0
    exact_symbol_count: int = 0
    erasure_symbol_count: int = 0
    outer_decode_success: bool = False
    block_results: list[dict[str, Any]] | None = None
    symbol_aggregation: list[dict[str, Any]] | None = None
    outer_code_decode: dict[str, Any] | None = None


class PayloadCodec:
    def __init__(
        self,
        net_secret_bit_length: int,
        frame_data_bits: int,
        ac_variant: str = "profiled_robust",
        ac_profile: str = "auto",
        replica_count: int = 1,
        ecc_scheme: str = "auto",
        ecc_repetition: int = 3,
        ecc_symbol_bits: int = 8,
        ecc_max_symbol_bits: int | None = None,
        ecc_min_parity_symbols: int = 2,
        ecc_redundancy_ratio: float = 1.5,
        interleave_enable: bool = True,
        interleave_stride: int = 5,
        key: bytes | None = None,
        bucket_count: int = 4,
        v3_symbol_bits: int = 4,
        v3_outer_code_n: int = 8,
        v3_outer_code_k: int = 4,
        v3_slot_tag_bits: int = 5,
        v3_slot_replicas: int = 2,
        v3_min_decode_symbols: int | None = None,
        v4_symbol_bits: int = 4,
        v4_outer_code_n: int = 10,
        v4_outer_code_k: int = 4,
        v4_segment_pilot_bits: int = 10,
        v4_segment_check_bits: int = 8,
        v4_min_decode_symbols: int | None = None,
        v4_segment_replicas: int = 1,
        v4_soft_pilot_match_rate_min: float = (5.0 / 6.0),
        v4_soft_check_match_rate_min: float = 0.8,
        v5_symbol_bits: int = 4,
        v5_outer_code_n: int = 12,
        v5_outer_code_k: int = 4,
        v5_block_replicas: int = 2,
        v5_anchor_length: int = 8,
        v5_block_local_check_bits: int = 6,
        v5_block_local_check_type: str = "hmac",
        v5_anchor_min_match_ratio: float = 0.75,
        v5_block_decode_mode: str = "exact_or_erasure",
        v5_interleave_mode: str = "spread_far",
        robust_ablation: str = "full",
    ) -> None:
        if int(net_secret_bit_length) <= 0:
            raise ValueError("net_secret_bit_length must be positive.")
        if int(frame_data_bits) <= 0:
            raise ValueError("frame_data_bits must be positive.")

        self.net_secret_bit_length = int(net_secret_bit_length)
        self.frame_data_bits = int(frame_data_bits)
        self.ac_variant = str(ac_variant).strip().lower()
        self.ac_profile = str(ac_profile).strip().lower()
        self.requested_replica_count = int(replica_count)
        self.requested_ecc_scheme = str(ecc_scheme).strip().lower()
        self.ecc_scheme = self.requested_ecc_scheme
        self.ecc_repetition = int(ecc_repetition)
        self.ecc_symbol_bits = int(ecc_symbol_bits)
        self.ecc_max_symbol_bits = int(
            self.ecc_symbol_bits if ecc_max_symbol_bits is None else ecc_max_symbol_bits
        )
        self.ecc_min_parity_symbols = int(ecc_min_parity_symbols)
        self.ecc_redundancy_ratio = float(ecc_redundancy_ratio)
        self.interleave_enable = bool(interleave_enable)
        self.interleave_stride = int(interleave_stride)
        self.key = bytes(key or b"")
        self.bucket_count = int(bucket_count)
        self.v3_symbol_bits = int(v3_symbol_bits)
        self.v3_outer_code_n = int(v3_outer_code_n)
        self.v3_outer_code_k = int(v3_outer_code_k)
        self.v3_slot_tag_bits = int(v3_slot_tag_bits)
        self.v3_slot_replicas = int(v3_slot_replicas)
        self.v3_min_decode_symbols = (
            None if v3_min_decode_symbols is None else int(v3_min_decode_symbols)
        )
        self.v4_symbol_bits = int(v4_symbol_bits)
        self.v4_outer_code_n = int(v4_outer_code_n)
        self.v4_outer_code_k = int(v4_outer_code_k)
        self.v4_segment_pilot_bits = int(v4_segment_pilot_bits)
        self.v4_segment_check_bits = int(v4_segment_check_bits)
        self.v4_min_decode_symbols = (
            None if v4_min_decode_symbols is None else int(v4_min_decode_symbols)
        )
        self.v4_segment_replicas = int(v4_segment_replicas)
        self.v4_soft_pilot_match_rate_min = float(v4_soft_pilot_match_rate_min)
        self.v4_soft_check_match_rate_min = float(v4_soft_check_match_rate_min)
        self.v5_symbol_bits = int(v5_symbol_bits)
        self.v5_outer_code_n = int(v5_outer_code_n)
        self.v5_outer_code_k = int(v5_outer_code_k)
        self.v5_block_replicas = int(v5_block_replicas)
        self.v5_anchor_length = int(v5_anchor_length)
        self.v5_block_local_check_bits = int(v5_block_local_check_bits)
        self.v5_block_local_check_type = str(v5_block_local_check_type).strip().lower()
        self.v5_anchor_min_match_ratio = float(v5_anchor_min_match_ratio)
        self.v5_block_decode_mode = str(v5_block_decode_mode).strip().lower()
        self.v5_interleave_mode = str(v5_interleave_mode).strip().lower()
        self.robust_ablation = str(robust_ablation).strip().lower().replace("-", "_")

        if self.ac_variant not in {"raw_bits", "profiled_robust"}:
            raise ValueError("ac_variant must be one of {'raw_bits', 'profiled_robust'}.")
        if self.ac_profile == "":
            raise ValueError("ac_profile must not be empty.")
        if self.requested_replica_count <= 0:
            raise ValueError("replica_count must be positive.")
        if self.ecc_scheme not in {"none", "repeat", "rs", "auto"}:
            raise ValueError("ecc_scheme must be one of {'none', 'repeat', 'rs', 'auto'}.")
        if self.ecc_scheme == "repeat":
            if self.ecc_repetition <= 0 or self.ecc_repetition % 2 == 0:
                raise ValueError("ecc_repetition must be a positive odd integer for repeat ECC.")
        if self.ecc_symbol_bits <= 0:
            raise ValueError("ecc_symbol_bits must be positive.")
        if self.ecc_max_symbol_bits <= 0:
            raise ValueError("ecc_max_symbol_bits must be positive.")
        if self.ecc_min_parity_symbols < 0:
            raise ValueError("ecc_min_parity_symbols must be >= 0.")
        if self.ecc_redundancy_ratio < 1.0:
            raise ValueError("ecc_redundancy_ratio must be >= 1.0.")
        if self.v3_symbol_bits <= 0:
            raise ValueError("v3_symbol_bits must be positive.")
        if self.v3_outer_code_n <= 0 or self.v3_outer_code_k <= 0:
            raise ValueError("v3_outer_code_n and v3_outer_code_k must be positive.")
        if self.v3_outer_code_n < self.v3_outer_code_k:
            raise ValueError("v3_outer_code_n must be >= v3_outer_code_k.")
        if self.v3_slot_tag_bits <= 0:
            raise ValueError("v3_slot_tag_bits must be positive.")
        if self.v3_slot_replicas <= 0:
            raise ValueError("v3_slot_replicas must be positive.")
        if self.v3_min_decode_symbols is not None and self.v3_min_decode_symbols <= 0:
            raise ValueError("v3_min_decode_symbols must be positive when provided.")
        if self.v4_symbol_bits <= 0:
            raise ValueError("v4_symbol_bits must be positive.")
        if self.v4_outer_code_n <= 0 or self.v4_outer_code_k <= 0:
            raise ValueError("v4_outer_code_n and v4_outer_code_k must be positive.")
        if self.v4_outer_code_n < self.v4_outer_code_k:
            raise ValueError("v4_outer_code_n must be >= v4_outer_code_k.")
        if self.v4_segment_pilot_bits <= 0:
            raise ValueError("v4_segment_pilot_bits must be positive.")
        if self.v4_segment_check_bits <= 0:
            raise ValueError("v4_segment_check_bits must be positive.")
        if self.v4_min_decode_symbols is not None and self.v4_min_decode_symbols <= 0:
            raise ValueError("v4_min_decode_symbols must be positive when provided.")
        if self.v4_segment_replicas <= 0:
            raise ValueError("v4_segment_replicas must be positive.")
        if not (0.0 <= self.v4_soft_pilot_match_rate_min <= 1.0):
            raise ValueError("v4_soft_pilot_match_rate_min must be in [0, 1].")
        if not (0.0 <= self.v4_soft_check_match_rate_min <= 1.0):
            raise ValueError("v4_soft_check_match_rate_min must be in [0, 1].")
        if self.bucket_count <= 0:
            raise ValueError("bucket_count must be positive.")
        if self.v5_symbol_bits <= 0:
            raise ValueError("v5_symbol_bits must be positive.")
        if self.v5_outer_code_n <= 0 or self.v5_outer_code_k <= 0:
            raise ValueError("v5_outer_code_n and v5_outer_code_k must be positive.")
        if self.v5_outer_code_n < self.v5_outer_code_k:
            raise ValueError("v5_outer_code_n must be >= v5_outer_code_k.")
        if self.v5_block_replicas <= 0:
            raise ValueError("v5_block_replicas must be positive.")
        if self.v5_anchor_length <= 0:
            raise ValueError("v5_anchor_length must be positive.")
        if self.v5_block_local_check_bits <= 0:
            raise ValueError("v5_block_local_check_bits must be positive.")
        if self.v5_block_local_check_type not in {"hmac", "crc8"}:
            raise ValueError("v5_block_local_check_type must be 'hmac' or 'crc8'.")
        if self.v5_block_local_check_type == "crc8" and self.v5_block_local_check_bits != 8:
            raise ValueError("v5_block_local_check_bits must be 8 when v5_block_local_check_type='crc8'.")
        if not (0.0 <= self.v5_anchor_min_match_ratio <= 1.0):
            raise ValueError("v5_anchor_min_match_ratio must be in [0, 1].")
        if self.v5_block_decode_mode not in {"exact_or_erasure"}:
            raise ValueError("v5_block_decode_mode must be 'exact_or_erasure'.")
        if self.v5_interleave_mode not in {"spread_far"}:
            raise ValueError("v5_interleave_mode must be 'spread_far'.")
        if self.robust_ablation not in {"full", "global_ac", "no_search", "no_check", "no_replica", "no_outer"}:
            raise ValueError(
                "robust_ablation must be one of "
                "{'full', 'global_ac', 'no_search', 'no_check', 'no_replica', 'no_outer'}."
            )

        self._rs = None
        self._rs_error: str | None = None
        self._resolved_ecc_scheme = self.ecc_scheme
        self._rs_symbol_bits = 0
        self._rs_payload_symbols = 0
        self._rs_codeword_symbols = 0
        self._net_padding_bits = 0
        self._payload_bitwidth = self.net_secret_bit_length
        self._resolved_variant = self.ac_variant
        self._resolved_profile = self.ac_profile
        self._resolved_replica_count = self.requested_replica_count
        self._v3_outer_codec: GF16OuterCodec | None = None
        self._v3_slot_codec: SlotCodecV3 | None = None
        self._v3_payload_symbol_count = 0
        self._v3_payload_symbol_padding = 0
        self._v3_payload_bitwidth = 0
        self._v3_net_padding_bits = 0
        self._v3_min_decode_symbols_effective = 0
        self._v4_outer_codec: GF16OuterCodec | None = None
        self._v4_segment_codec: SegmentCodecV4 | None = None
        self._v4_payload_symbol_count = 0
        self._v4_payload_symbol_padding = 0
        self._v4_payload_bitwidth = 0
        self._v4_net_padding_bits = 0
        self._v4_min_decode_symbols_effective = 0
        self._v5_outer_codec: GF2mOuterCodec | None = None
        self._v5_payload_symbol_count = 0
        self._v5_payload_symbol_padding = 0
        self._v5_payload_bitwidth = 0
        self._v5_net_padding_bits = 0
        self._v5_min_decode_symbols_effective = 0

        self._resolve_variant_profile()
        self._initialize_ecc_backend()

    def _resolve_variant_profile(self) -> None:
        if self.ac_variant == "raw_bits":
            self._resolved_variant = "raw_bits"
            self._resolved_profile = "raw_bits"
            self._resolved_replica_count = 1
            self.ecc_scheme = "none"
            self.interleave_enable = False
            return

        self._resolved_variant = "profiled_robust"
        if (
            self.ac_profile in {
                "short16_v5_syncblock",
                "short32_v5_syncblock",
                "short64_v5_syncblock",
                "short128_v5_syncblock",
                "v5_syncblock",
                "short16_v6_syncblock",
                "short32_v6_syncblock",
                "short64_v6_syncblock",
                "short128_v6_syncblock",
                "v6_syncblock",
            }
            and self.net_secret_bit_length in {16, 32, 64, 128}
        ):
            if self.ac_profile in {
                "short16_v6_syncblock",
                "short32_v6_syncblock",
                "short64_v6_syncblock",
                "short128_v6_syncblock",
                "v6_syncblock",
            }:
                self._resolved_profile = "short16_v6_syncblock"
            else:
                self._resolved_profile = "short16_v5_syncblock"
            self._resolved_replica_count = int(self.v5_block_replicas)
        elif self.ac_profile in {"short16_v4_segmented"} and self.net_secret_bit_length == 16:
            self._resolved_profile = "short16_v4_segmented"
            self._resolved_replica_count = 1
        elif self.ac_profile in {"short16_v4_robustpair"} and self.net_secret_bit_length == 16:
            self._resolved_profile = "short16_v4_robustpair"
            self._resolved_replica_count = int(self.v4_segment_replicas)
        elif self.ac_profile in {"short16_v3_del10"} and self.net_secret_bit_length == 16:
            self._resolved_profile = "short16_v3_del10"
            self._resolved_replica_count = int(self.v3_slot_replicas)
        elif self.ac_profile in {"auto", "short16_v2"} and self.net_secret_bit_length == 16:
            self._resolved_profile = "short16_v2"
            self._resolved_replica_count = 2
        elif self.ac_profile in {"short16_v1"} and self.net_secret_bit_length == 16:
            self._resolved_profile = "short16_v1"
            self._resolved_replica_count = 2
        else:
            self._resolved_profile = "default"
            self._resolved_replica_count = 1

    def _initialize_ecc_backend(self) -> None:
        if self._resolved_profile in {"short16_v5_syncblock", "short16_v6_syncblock"}:
            self._initialize_v5_backend()
            self._resolved_ecc_scheme = "v5_outer_code"
            return

        if self._resolved_profile in {"short16_v4_segmented", "short16_v4_robustpair"}:
            self._initialize_v4_backend()
            self._resolved_ecc_scheme = "v4_outer_code"
            return

        if self._resolved_profile == "short16_v3_del10":
            self._initialize_v3_backend()
            self._resolved_ecc_scheme = "v3_outer_code"
            return

        if self.ecc_scheme in {"none", "repeat"}:
            self._resolved_ecc_scheme = self.ecc_scheme
            return

        rs_cls, rs_error = _import_generalized_rs()
        self._rs_error = rs_error
        if rs_cls is None:
            if self.ecc_scheme == "rs":
                raise RuntimeError(
                    "ACArithmetic ecc_scheme='rs' requires the optional 'galois' dependency."
                )
            self._resolved_ecc_scheme = "repeat"
            return

        try:
            symbol_bits, payload_symbols, codeword_symbols = _choose_rs_symbol_params(
                net_secret_bit_length=self.net_secret_bit_length,
                preferred_symbol_bits=self.ecc_symbol_bits,
                max_symbol_bits=self.ecc_max_symbol_bits,
                redundancy_ratio=self.ecc_redundancy_ratio,
                min_parity_symbols=self.ecc_min_parity_symbols,
            )
            self._payload_bitwidth = int(payload_symbols * symbol_bits)
            self._net_padding_bits = int(self._payload_bitwidth - self.net_secret_bit_length)
            self._rs_symbol_bits = int(symbol_bits)
            self._rs_payload_symbols = int(payload_symbols)
            self._rs_codeword_symbols = int(codeword_symbols)
            self._rs = _run_silently(
                rs_cls,
                field_size=2,
                message_length=self._rs_codeword_symbols,
                payload_length=self._rs_payload_symbols,
                symbol_size=self._rs_symbol_bits,
                p_factor=1,
                debug=False,
            )
            self._resolved_ecc_scheme = "rs"
        except Exception as exc:
            self._rs = None
            self._rs_error = str(exc)
            if self.ecc_scheme == "rs":
                raise RuntimeError(
                    f"Failed to initialize ACArithmetic Reed-Solomon backend: {exc}"
                ) from exc
            self._resolved_ecc_scheme = "repeat"

    def _initialize_v3_backend(self) -> None:
        self._v3_payload_symbol_count = int(math.ceil(self.net_secret_bit_length / float(self.v3_symbol_bits)))
        self._v3_payload_bitwidth = int(self._v3_payload_symbol_count * self.v3_symbol_bits)
        self._v3_net_padding_bits = int(self._v3_payload_bitwidth - self.net_secret_bit_length)
        if self.v3_outer_code_k < self._v3_payload_symbol_count:
            raise ValueError(
                "v3_outer_code_k must be >= payload symbol count "
                f"({self._v3_payload_symbol_count}) for short16_v3_del10."
            )
        self._v3_payload_symbol_padding = int(self.v3_outer_code_k - self._v3_payload_symbol_count)
        self._v3_outer_codec = GF16OuterCodec(
            payload_symbols=int(self.v3_outer_code_k),
            codeword_symbols=int(self.v3_outer_code_n),
        )
        self._v3_slot_codec = SlotCodecV3(
            key=self.key,
            symbol_bits=int(self.v3_symbol_bits),
            tag_bits=int(self.v3_slot_tag_bits),
        )
        self._v3_min_decode_symbols_effective = int(
            min(
                self.v3_outer_code_n,
                self.v3_min_decode_symbols
                if self.v3_min_decode_symbols is not None
                else max(self.v3_outer_code_k + 2, self._v3_payload_symbol_count + 2),
            )
        )

    def _initialize_v4_backend(self) -> None:
        self._v4_payload_symbol_count = int(math.ceil(self.net_secret_bit_length / float(self.v4_symbol_bits)))
        self._v4_payload_bitwidth = int(self._v4_payload_symbol_count * self.v4_symbol_bits)
        self._v4_net_padding_bits = int(self._v4_payload_bitwidth - self.net_secret_bit_length)
        if self.v4_outer_code_k < self._v4_payload_symbol_count:
            raise ValueError(
                "v4_outer_code_k must be >= payload symbol count "
                f"({self._v4_payload_symbol_count}) for {self._resolved_profile}."
            )
        self._v4_payload_symbol_padding = int(self.v4_outer_code_k - self._v4_payload_symbol_count)
        self._v4_outer_codec = GF16OuterCodec(
            payload_symbols=int(self.v4_outer_code_k),
            codeword_symbols=int(self.v4_outer_code_n),
        )
        self._v4_segment_codec = SegmentCodecV4(
            key=self.key,
            symbol_bits=int(self.v4_symbol_bits),
            pilot_bits=int(self.v4_segment_pilot_bits),
            check_bits=int(self.v4_segment_check_bits),
        )
        self._v4_min_decode_symbols_effective = int(
            min(
                self.v4_outer_code_n,
                self.v4_min_decode_symbols
                if self.v4_min_decode_symbols is not None
                else max(self.v4_outer_code_k + 2, self._v4_payload_symbol_count + 2),
            )
        )

    def _initialize_v5_backend(self) -> None:
        self._v5_payload_symbol_count = int(math.ceil(self.net_secret_bit_length / float(self.v5_symbol_bits)))
        self._v5_payload_bitwidth = int(self._v5_payload_symbol_count * self.v5_symbol_bits)
        self._v5_net_padding_bits = int(self._v5_payload_bitwidth - self.net_secret_bit_length)
        if self.v5_outer_code_k < self._v5_payload_symbol_count:
            raise ValueError(
                "v5_outer_code_k must be >= payload symbol count "
                f"({self._v5_payload_symbol_count}) for short16_v5_syncblock."
            )
        self._v5_payload_symbol_padding = int(self.v5_outer_code_k - self._v5_payload_symbol_count)
        self._v5_outer_codec = GF2mOuterCodec(
            payload_symbols=int(self.v5_outer_code_k),
            codeword_symbols=int(self.v5_outer_code_n),
            symbol_bits=int(self.v5_symbol_bits),
        )
        self._v5_min_decode_symbols_effective = int(self.v5_outer_code_k)

    def _pad_net_bits_for_rs(self, net_bits: str) -> str:
        if self._payload_bitwidth <= len(net_bits):
            return net_bits
        return ("0" * (self._payload_bitwidth - len(net_bits))) + net_bits

    def _strip_net_padding_bits(self, payload_bits: str) -> str:
        if self._net_padding_bits <= 0:
            return payload_bits
        return payload_bits[self._net_padding_bits :]

    def _choose_effective_frame_data_bits(self, interleaved_bits_length: int) -> int:
        requested = int(self.frame_data_bits)
        total_bits = int(interleaved_bits_length)
        if total_bits <= 0:
            return requested
        if total_bits <= requested:
            return total_bits

        if self._resolved_ecc_scheme == "rs" and self._rs_symbol_bits > 0:
            alignment = int(self._rs_symbol_bits)
        else:
            alignment = 4 if requested >= 4 else 1

        candidates = list(range(alignment, requested + 1, alignment))
        if requested not in candidates:
            candidates.append(requested)

        scored: list[tuple[int, int, int, int]] = []
        for width in sorted(set(candidates)):
            if width <= 0:
                continue
            frame_count = int(math.ceil(float(total_bits) / float(width)))
            pad_bits = int((frame_count * width) - total_bits)
            scored.append((frame_count, pad_bits, requested - width, width))

        if not scored:
            return requested
        scored.sort()
        return int(scored[0][3])

    def _encode_ecc(self, net_bits: str) -> str:
        if self._resolved_ecc_scheme == "none":
            return net_bits
        if self._resolved_ecc_scheme == "repeat":
            return "".join(bit * self.ecc_repetition for bit in net_bits)
        if self._resolved_ecc_scheme == "rs":
            if self._rs is None:
                raise RuntimeError("Reed-Solomon backend is not initialized.")
            padded_bits = self._pad_net_bits_for_rs(net_bits)
            payload_symbols = _payload_bits_to_rs_symbols(padded_bits, self._rs_symbol_bits)
            codeword_symbols = _run_silently(self._rs.encode, payload_symbols)
            return _symbols_to_bits([int(x) for x in codeword_symbols], self._rs_symbol_bits)
        raise RuntimeError(f"Unsupported ecc_scheme: {self._resolved_ecc_scheme}")

    def _decode_single_message_chunks(
        self,
        frame_data_chunks: list[str],
        reference_plan: PayloadPlan,
    ) -> DecodedPayloadResult:
        recovered_chunks = [_coerce_bitstring(chunk) for chunk in frame_data_chunks]
        expected_frame_count = int(reference_plan.message_frame_count)
        expected_chunk_width = int(reference_plan.frame_data_bits)
        if len(recovered_chunks) < expected_frame_count:
            recovered_chunks = recovered_chunks + [""] * (expected_frame_count - len(recovered_chunks))
        recovered_chunks = recovered_chunks[:expected_frame_count]

        normalized_chunks = []
        populated_chunks = 0
        for chunk in recovered_chunks:
            if chunk != "":
                populated_chunks += 1
            if len(chunk) < expected_chunk_width:
                chunk = chunk + ("0" * (expected_chunk_width - len(chunk)))
            normalized_chunks.append(chunk[:expected_chunk_width])

        recovered_interleaved = "".join(normalized_chunks)
        recovered_interleaved = recovered_interleaved[: len(reference_plan.interleaved_bits)]
        recovered_coded = self._deinterleave(recovered_interleaved, reference_plan.interleave_meta)
        recovered_coded = recovered_coded[: len(reference_plan.coded_bits)]
        recovered_net_bits, residual, status = self._decode_ecc(recovered_coded)
        coverage = float(populated_chunks / expected_frame_count) if expected_frame_count > 0 else 0.0
        ecc_ok = bool(recovered_net_bits is not None and status == "ok")

        return DecodedPayloadResult(
            recovered_net_bits=recovered_net_bits,
            recovered_coded_bits=recovered_coded,
            recovered_interleaved_bits=recovered_interleaved,
            ecc_ok=ecc_ok,
            ecc_residual=float(residual),
            ecc_status=str(status),
            frame_data_coverage=float(coverage),
        )

    @staticmethod
    def _bitwise_vote_payloads(payloads: list[str]) -> str:
        if not payloads:
            return ""
        width = len(payloads[0])
        voted = []
        for idx in range(width):
            ones = sum(1 for payload in payloads if payload[idx] == "1")
            voted.append("1" if ones * 2 >= len(payloads) else "0")
        return "".join(voted)

    def _decode_ecc(self, coded_bits: str) -> tuple[str | None, float, str]:
        if self._resolved_ecc_scheme == "none":
            if len(coded_bits) < self.net_secret_bit_length:
                return None, 1.0, "insufficient_bits"
            return coded_bits[: self.net_secret_bit_length], 0.0, "ok"

        if self._resolved_ecc_scheme == "repeat":
            expected_len = self.net_secret_bit_length * self.ecc_repetition
            if len(coded_bits) < expected_len:
                return None, 1.0, "insufficient_bits"

            out_bits: list[str] = []
            for idx in range(0, expected_len, self.ecc_repetition):
                chunk = coded_bits[idx: idx + self.ecc_repetition]
                majority, _ = _majority_bit(chunk)
                out_bits.append(majority)
            recovered = "".join(out_bits)
            canonical = self._encode_ecc(recovered)
            residual = float(_hamming_distance(coded_bits[:expected_len], canonical) / expected_len) if expected_len > 0 else 1.0
            status = "ok" if residual <= 0.25 else "partial"
            return recovered, residual, status

        if self._resolved_ecc_scheme == "rs":
            expected_len = len(coded_bits)
            if len(coded_bits) < expected_len:
                return None, 1.0, "insufficient_bits"
            if self._rs is None:
                return None, 1.0, "rs_backend_unavailable"
            if expected_len == 0 or expected_len % self._rs_symbol_bits != 0:
                return None, 1.0, "invalid_codeword_length"

            observed_bits = coded_bits[:expected_len]
            codeword_symbols = _bits_to_symbols(observed_bits, self._rs_symbol_bits)
            decode_status = "ok"
            try:
                payload_symbols = _run_silently(
                    self._rs.decode,
                    [int(x) for x in codeword_symbols],
                )
                payload_symbols = _normalize_payload_symbol_sequence_length(
                    payload_symbols,
                    self._rs_payload_symbols,
                    context="ACArithmetic Reed-Solomon decoder",
                )
            except Exception:
                payload_symbols = _normalize_payload_symbol_sequence_length(
                    codeword_symbols[: self._rs_payload_symbols],
                    self._rs_payload_symbols,
                    context="ACArithmetic Reed-Solomon fallback",
                )
                decode_status = "partial"

            payload_bits = _rs_payload_symbols_to_bits(
                payload_symbols[: self._rs_payload_symbols],
                self._rs_symbol_bits,
            )
            recovered_net_bits = self._strip_net_padding_bits(payload_bits)
            canonical = self._encode_ecc(recovered_net_bits)
            compare_len = max(len(observed_bits), len(canonical))
            observed_cmp = observed_bits.rjust(compare_len, "0")
            canonical_cmp = canonical.rjust(compare_len, "0")
            residual = float(_hamming_distance(observed_cmp, canonical_cmp) / compare_len) if compare_len > 0 else 1.0
            return recovered_net_bits, residual, decode_status

        raise RuntimeError(f"Unsupported ecc_scheme: {self._resolved_ecc_scheme}")

    @staticmethod
    def _apply_permutation(bits: str, permutation: list[int]) -> str:
        out = ["0"] * len(bits)
        for src_idx, dst_idx in enumerate(permutation):
            out[dst_idx] = bits[src_idx]
        return "".join(out)

    @staticmethod
    def _invert_permutation(bits: str, permutation: list[int]) -> str:
        out = ["0"] * len(bits)
        for src_idx, dst_idx in enumerate(permutation):
            out[src_idx] = bits[dst_idx]
        return "".join(out)

    def _interleave(self, coded_bits: str) -> tuple[str, dict[str, Any]]:
        if (not self.interleave_enable) or len(coded_bits) <= 1:
            return coded_bits, {
                "enabled": bool(self.interleave_enable),
                "requested_stride": int(self.interleave_stride),
                "effective_stride": 1,
            }

        permutation = _build_permutation(len(coded_bits), self.interleave_stride)
        interleaved = self._apply_permutation(coded_bits, permutation)
        return interleaved, {
            "enabled": True,
            "requested_stride": int(self.interleave_stride),
            "effective_stride": _co_prime_stride(len(coded_bits), self.interleave_stride),
        }

    def _deinterleave(self, interleaved_bits: str, interleave_meta: dict[str, Any]) -> str:
        if not bool(interleave_meta.get("enabled", False)) or len(interleaved_bits) <= 1:
            return interleaved_bits
        permutation = _build_permutation(
            len(interleaved_bits),
            int(interleave_meta.get("effective_stride", self.interleave_stride)),
        )
        return self._invert_permutation(interleaved_bits, permutation)

    def _pad_net_bits_for_v3(self, net_bits: str) -> str:
        if self._v3_payload_bitwidth <= len(net_bits):
            return net_bits
        return net_bits + ("0" * (self._v3_payload_bitwidth - len(net_bits)))

    def _strip_v3_net_padding_bits(self, payload_bits: str) -> str:
        return str(payload_bits)[: self.net_secret_bit_length]

    def _pad_net_bits_for_v4(self, net_bits: str) -> str:
        if self._v4_payload_bitwidth <= len(net_bits):
            return net_bits
        return net_bits + ("0" * (self._v4_payload_bitwidth - len(net_bits)))

    def _strip_v4_net_padding_bits(self, payload_bits: str) -> str:
        return str(payload_bits)[: self.net_secret_bit_length]

    def _pad_net_bits_for_v5(self, net_bits: str) -> str:
        if self._v5_payload_bitwidth <= len(net_bits):
            return net_bits
        return net_bits + ("0" * (self._v5_payload_bitwidth - len(net_bits)))

    def _strip_v5_net_padding_bits(self, payload_bits: str) -> str:
        return str(payload_bits)[: self.net_secret_bit_length]

    def _build_v3_plan(self, normalized: str) -> PayloadPlan:
        if self._v3_outer_codec is None or self._v3_slot_codec is None:
            raise RuntimeError("short16_v3_del10 requires initialized V3 codecs.")

        payload_bits = self._pad_net_bits_for_v3(normalized)
        payload_symbols = _bits_to_symbols(payload_bits, self.v3_symbol_bits)
        padded_payload_symbols = list(payload_symbols) + ([0] * self._v3_payload_symbol_padding)
        codeword_symbols = self._v3_outer_codec.encode(padded_payload_symbols)
        codeword_bits = _symbols_to_bits(codeword_symbols, self.v3_symbol_bits)

        replica_frame_data_chunks: list[list[str]] = []
        for replica_index in range(int(self.v3_slot_replicas)):
            replica_slots: list[str] = []
            for symbol_index, symbol_value in enumerate(codeword_symbols):
                slot_id = int((symbol_index * self.v3_slot_replicas) + replica_index)
                slot_record = self._v3_slot_codec.build_slot(
                    slot_id=slot_id,
                    symbol_index=symbol_index,
                    replica_index=replica_index,
                    symbol_value=int(symbol_value),
                )
                replica_slots.append(slot_record.slot_bits)
            replica_frame_data_chunks.append(replica_slots)

        slot_records: list[SlotRecord] = []
        for symbol_index in range(int(self.v3_outer_code_n)):
            for replica_index in range(int(self.v3_slot_replicas)):
                slot_id = int((symbol_index * self.v3_slot_replicas) + replica_index)
                slot_record = self._v3_slot_codec.build_slot(
                    slot_id=slot_id,
                    symbol_index=symbol_index,
                    replica_index=replica_index,
                    symbol_value=int(codeword_symbols[symbol_index]),
                )
                slot_records.append(slot_record)

        slot_bit_length = int(self._v3_slot_codec.slot_bit_length)
        frame_data_chunks = [record.slot_bits for record in slot_records]
        return PayloadPlan(
            variant=str(self._resolved_variant),
            profile=str(self._resolved_profile),
            net_bits=normalized,
            coded_bits=codeword_bits,
            interleaved_bits=codeword_bits,
            base_frame_data_chunks=[format(int(symbol), f"0{self.v3_symbol_bits}b") for symbol in codeword_symbols],
            replica_frame_data_chunks=replica_frame_data_chunks,
            frame_data_chunks=frame_data_chunks,
            replica_count=int(self.v3_slot_replicas),
            message_frame_count=int(self.v3_outer_code_n),
            frame_count=int(len(slot_records)),
            frame_data_bits=int(slot_bit_length),
            frame_index_bits=0,
            pad_bits=0,
            ecc_meta={
                "requested_scheme": self.requested_ecc_scheme,
                "resolved_scheme": "v3_outer_code",
                "repetition": 1,
                "symbol_bits": int(self.v3_symbol_bits),
                "payload_symbols": int(self._v3_payload_symbol_count),
                "codeword_symbols": int(self.v3_outer_code_n),
                "nominal_codeword_symbols": int(self.v3_outer_code_n),
                "actual_codeword_symbols": int(self.v3_outer_code_n),
                "parity_symbols": int(self.v3_outer_code_n - self.v3_outer_code_k),
                "net_padding_bits": int(self._v3_net_padding_bits),
                "payload_bitwidth": int(self._v3_payload_bitwidth),
                "rs_backend_available": True,
                "fallback_reason": None,
                "coded_bit_length": len(codeword_bits),
                "requested_frame_data_bits": int(self.frame_data_bits),
                "effective_frame_data_bits": int(slot_bit_length),
            },
            interleave_meta={
                "enabled": False,
                "requested_stride": int(self.interleave_stride),
                "effective_stride": 1,
            },
            strategy_meta={
                "requested_variant": str(self.ac_variant),
                "resolved_variant": str(self._resolved_variant),
                "requested_profile": str(self.ac_profile),
                "resolved_profile": str(self._resolved_profile),
                "requested_replica_count": int(self.requested_replica_count),
                "resolved_replica_count": int(self.v3_slot_replicas),
                "message_frame_count": int(self.v3_outer_code_n),
                "total_frame_count": int(len(slot_records)),
            },
            unit_kind="slot",
            slot_records=slot_records,
            slot_count=int(len(slot_records)),
            slot_bit_length=int(slot_bit_length),
            slot_symbol_bits=int(self.v3_symbol_bits),
            slot_tag_bits=int(self.v3_slot_tag_bits),
            slot_replicas=int(self.v3_slot_replicas),
            symbol_count=int(self.v3_outer_code_n),
            outer_code_meta={
                "scheme": "gf16_evaluation",
                "payload_symbol_bits": int(self.v3_symbol_bits),
                "payload_symbol_count": int(self._v3_payload_symbol_count),
                "payload_symbol_padding": int(self._v3_payload_symbol_padding),
                "outer_code_k": int(self.v3_outer_code_k),
                "outer_code_n": int(self.v3_outer_code_n),
                "replicas": int(self.v3_slot_replicas),
                "slot_bit_length": int(slot_bit_length),
                "min_decode_symbols": int(self._v3_min_decode_symbols_effective),
            },
        )

    def _build_v4_plan(self, normalized: str) -> PayloadPlan:
        if self._v4_outer_codec is None or self._v4_segment_codec is None:
            raise RuntimeError(f"{self._resolved_profile} requires initialized V4 codecs.")

        payload_bits = self._pad_net_bits_for_v4(normalized)
        payload_symbols = _bits_to_symbols(payload_bits, self.v4_symbol_bits)
        padded_payload_symbols = list(payload_symbols) + ([0] * self._v4_payload_symbol_padding)
        codeword_symbols = self._v4_outer_codec.encode(padded_payload_symbols)
        codeword_bits = _symbols_to_bits(codeword_symbols, self.v4_symbol_bits)

        segment_records: list[SegmentRecord] = []
        for segment_index, symbol_value in enumerate(codeword_symbols):
            segment_records.append(
                self._v4_segment_codec.build_segment(
                    segment_index=segment_index,
                    symbol_index=segment_index,
                    symbol_value=int(symbol_value),
                )
            )

        segment_bit_length = int(self._v4_segment_codec.segment_bit_length)
        frame_data_chunks = [record.segment_bits for record in segment_records]
        return PayloadPlan(
            variant=str(self._resolved_variant),
            profile=str(self._resolved_profile),
            net_bits=normalized,
            coded_bits=codeword_bits,
            interleaved_bits=codeword_bits,
            base_frame_data_chunks=[format(int(symbol), f"0{self.v4_symbol_bits}b") for symbol in codeword_symbols],
            replica_frame_data_chunks=[list(frame_data_chunks)],
            frame_data_chunks=frame_data_chunks,
            replica_count=1,
            message_frame_count=int(self.v4_outer_code_n),
            frame_count=int(len(segment_records)),
            frame_data_bits=int(segment_bit_length),
            frame_index_bits=0,
            pad_bits=0,
            ecc_meta={
                "requested_scheme": self.requested_ecc_scheme,
                "resolved_scheme": "v4_outer_code",
                "repetition": 1,
                "symbol_bits": int(self.v4_symbol_bits),
                "payload_symbols": int(self._v4_payload_symbol_count),
                "codeword_symbols": int(self.v4_outer_code_n),
                "nominal_codeword_symbols": int(self.v4_outer_code_n),
                "actual_codeword_symbols": int(self.v4_outer_code_n),
                "parity_symbols": int(self.v4_outer_code_n - self.v4_outer_code_k),
                "net_padding_bits": int(self._v4_net_padding_bits),
                "payload_bitwidth": int(self._v4_payload_bitwidth),
                "rs_backend_available": True,
                "fallback_reason": None,
                "coded_bit_length": len(codeword_bits),
                "requested_frame_data_bits": int(self.frame_data_bits),
                "effective_frame_data_bits": int(segment_bit_length),
            },
            interleave_meta={
                "enabled": False,
                "requested_stride": int(self.interleave_stride),
                "effective_stride": 1,
            },
            strategy_meta={
                "requested_variant": str(self.ac_variant),
                "resolved_variant": str(self._resolved_variant),
                "requested_profile": str(self.ac_profile),
                "resolved_profile": str(self._resolved_profile),
                "requested_replica_count": int(self.requested_replica_count),
                "resolved_replica_count": 1,
                "message_frame_count": int(self.v4_outer_code_n),
                "total_frame_count": int(len(segment_records)),
            },
            unit_kind="segment",
            segment_records=segment_records,
            segment_count=int(len(segment_records)),
            segment_bit_length=int(segment_bit_length),
            segment_symbol_bits=int(self.v4_symbol_bits),
            segment_pilot_bits=int(self.v4_segment_pilot_bits),
            segment_check_bits=int(self.v4_segment_check_bits),
            segment_replicas=1,
            symbol_count=int(self.v4_outer_code_n),
            outer_code_meta={
                "scheme": "gf16_evaluation",
                "payload_symbol_bits": int(self.v4_symbol_bits),
                "payload_symbol_count": int(self._v4_payload_symbol_count),
                "payload_symbol_padding": int(self._v4_payload_symbol_padding),
                "outer_code_k": int(self.v4_outer_code_k),
                "outer_code_n": int(self.v4_outer_code_n),
                "segment_bit_length": int(segment_bit_length),
                "segment_pilot_bits": int(self.v4_segment_pilot_bits),
                "segment_check_bits": int(self.v4_segment_check_bits),
                "segment_replicas": 1,
                "min_decode_symbols": int(self._v4_min_decode_symbols_effective),
            },
        )

    def _build_v4_robustpair_plan(self, normalized: str) -> PayloadPlan:
        if self._v4_outer_codec is None or self._v4_segment_codec is None:
            raise RuntimeError("short16_v4_robustpair requires initialized V4 codecs.")

        payload_bits = self._pad_net_bits_for_v4(normalized)
        payload_symbols = _bits_to_symbols(payload_bits, self.v4_symbol_bits)
        padded_payload_symbols = list(payload_symbols) + ([0] * self._v4_payload_symbol_padding)
        codeword_symbols = self._v4_outer_codec.encode(padded_payload_symbols)
        codeword_bits = _symbols_to_bits(codeword_symbols, self.v4_symbol_bits)

        replica_count = int(self.v4_segment_replicas)
        segment_records: list[SegmentRecord] = []
        replica_frame_data_chunks: list[list[str]] = []
        for replica_index in range(replica_count):
            replica_chunks: list[str] = []
            for symbol_index, symbol_value in enumerate(codeword_symbols):
                segment_index = int((replica_index * len(codeword_symbols)) + symbol_index)
                record = self._v4_segment_codec.build_segment(
                    segment_index=segment_index,
                    symbol_index=symbol_index,
                    symbol_value=int(symbol_value),
                    replica_index=replica_index,
                    lane_index=replica_index,
                )
                segment_records.append(record)
                replica_chunks.append(record.segment_bits)
            replica_frame_data_chunks.append(replica_chunks)

        segment_bit_length = int(self._v4_segment_codec.segment_bit_length)
        frame_data_chunks = [record.segment_bits for record in segment_records]
        return PayloadPlan(
            variant=str(self._resolved_variant),
            profile=str(self._resolved_profile),
            net_bits=normalized,
            coded_bits=codeword_bits,
            interleaved_bits=codeword_bits,
            base_frame_data_chunks=[format(int(symbol), f"0{self.v4_symbol_bits}b") for symbol in codeword_symbols],
            replica_frame_data_chunks=replica_frame_data_chunks,
            frame_data_chunks=frame_data_chunks,
            replica_count=int(replica_count),
            message_frame_count=int(self.v4_outer_code_n),
            frame_count=int(len(segment_records)),
            frame_data_bits=int(segment_bit_length),
            frame_index_bits=0,
            pad_bits=0,
            ecc_meta={
                "requested_scheme": self.requested_ecc_scheme,
                "resolved_scheme": "v4_outer_code",
                "repetition": 1,
                "symbol_bits": int(self.v4_symbol_bits),
                "payload_symbols": int(self._v4_payload_symbol_count),
                "codeword_symbols": int(self.v4_outer_code_n),
                "nominal_codeword_symbols": int(self.v4_outer_code_n),
                "actual_codeword_symbols": int(self.v4_outer_code_n),
                "parity_symbols": int(self.v4_outer_code_n - self.v4_outer_code_k),
                "net_padding_bits": int(self._v4_net_padding_bits),
                "payload_bitwidth": int(self._v4_payload_bitwidth),
                "rs_backend_available": True,
                "fallback_reason": None,
                "coded_bit_length": len(codeword_bits),
                "requested_frame_data_bits": int(self.frame_data_bits),
                "effective_frame_data_bits": int(segment_bit_length),
            },
            interleave_meta={
                "enabled": False,
                "requested_stride": int(self.interleave_stride),
                "effective_stride": 1,
            },
            strategy_meta={
                "requested_variant": str(self.ac_variant),
                "resolved_variant": str(self._resolved_variant),
                "requested_profile": str(self.ac_profile),
                "resolved_profile": str(self._resolved_profile),
                "requested_replica_count": int(self.requested_replica_count),
                "resolved_replica_count": int(replica_count),
                "message_frame_count": int(self.v4_outer_code_n),
                "total_frame_count": int(len(segment_records)),
            },
            unit_kind="segment",
            segment_records=segment_records,
            segment_count=int(len(segment_records)),
            segment_bit_length=int(segment_bit_length),
            segment_symbol_bits=int(self.v4_symbol_bits),
            segment_pilot_bits=int(self.v4_segment_pilot_bits),
            segment_check_bits=int(self.v4_segment_check_bits),
            segment_replicas=int(replica_count),
            symbol_count=int(self.v4_outer_code_n),
            outer_code_meta={
                "scheme": "gf16_evaluation",
                "payload_symbol_bits": int(self.v4_symbol_bits),
                "payload_symbol_count": int(self._v4_payload_symbol_count),
                "payload_symbol_padding": int(self._v4_payload_symbol_padding),
                "outer_code_k": int(self.v4_outer_code_k),
                "outer_code_n": int(self.v4_outer_code_n),
                "segment_bit_length": int(segment_bit_length),
                "segment_pilot_bits": int(self.v4_segment_pilot_bits),
                "segment_check_bits": int(self.v4_segment_check_bits),
                "segment_replicas": int(replica_count),
                "logical_symbol_count": int(self.v4_outer_code_n),
                "physical_segment_count": int(len(segment_records)),
                "soft_pilot_match_rate_min": float(self.v4_soft_pilot_match_rate_min),
                "soft_check_match_rate_min": float(self.v4_soft_check_match_rate_min),
                "min_decode_symbols": int(self._v4_min_decode_symbols_effective),
            },
        )

    def _build_v5_syncblock_plan(self, normalized: str) -> PayloadPlan:
        if self._v5_outer_codec is None:
            raise RuntimeError("short16_v5_syncblock requires initialized V5 codecs.")

        payload_bits = self._pad_net_bits_for_v5(normalized)
        payload_symbols = _bits_to_symbols(payload_bits, self.v5_symbol_bits)
        padded_payload_symbols = list(payload_symbols) + ([0] * self._v5_payload_symbol_padding)
        codeword_symbols = self._v5_outer_codec.encode(padded_payload_symbols)
        codeword_bits = _symbols_to_bits(codeword_symbols, self.v5_symbol_bits)

        interleave_plan = build_interleaver(
            logical_symbol_count=int(self.v5_outer_code_n),
            replicas=int(self.v5_block_replicas),
            mode=str(self.v5_interleave_mode),
            key=self.key,
        )

        logical_symbol_records: list[LogicalSymbolRecordV5] = [
            LogicalSymbolRecordV5(
                symbol_index=int(symbol_index),
                symbol_value=int(symbol_value),
                replica_block_indices=[],
            )
            for symbol_index, symbol_value in enumerate(codeword_symbols)
        ]

        physical_block_records: list[PhysicalBlockRecordV5] = []
        replica_frame_data_chunks: list[list[str]] = [[] for _ in range(int(self.v5_block_replicas))]
        for record in interleave_plan.records:
            logical_symbol_index = int(record.logical_symbol_index)
            replica_index = int(record.replica_index)
            payload = encode_block_payload_bits(
                key=self.key,
                logical_symbol_index=int(logical_symbol_index),
                replica_index=int(replica_index),
                symbol_value=int(codeword_symbols[logical_symbol_index]),
                symbol_bits=int(self.v5_symbol_bits),
                local_check_bits=int(self.v5_block_local_check_bits),
                check_type=str(self.v5_block_local_check_type),
            )
            block_index = int(record.physical_order)
            physical_record = PhysicalBlockRecordV5(
                block_index=int(block_index),
                logical_symbol_index=int(logical_symbol_index),
                replica_index=int(replica_index),
                symbol_value=int(codeword_symbols[logical_symbol_index]),
                symbol_bits=str(payload["symbol_bits"]),
                anchor_pattern=build_anchor_pattern(
                    key=self.key,
                    logical_symbol_index=int(logical_symbol_index),
                    replica_index=int(replica_index),
                    anchor_length=int(self.v5_anchor_length),
                    bucket_count=int(self.bucket_count),
                ),
                local_check_bits=str(payload["local_check_bits"]),
                payload_bits=str(payload["payload_bits"]),
                planned_order=int(block_index),
                anchor_length=int(self.v5_anchor_length),
                payload_bit_length=int(len(str(payload["payload_bits"]))),
            )
            physical_block_records.append(physical_record)
            logical_symbol_records[logical_symbol_index].replica_block_indices.append(int(block_index))
            replica_frame_data_chunks[replica_index].append(str(payload["payload_bits"]))

        physical_block_records.sort(key=lambda item: int(item.block_index))
        for logical_record in logical_symbol_records:
            logical_record.replica_block_indices = sorted(
                int(index) for index in logical_record.replica_block_indices
            )

        frame_data_chunks = [record.payload_bits for record in physical_block_records]
        block_payload_bit_length = int(len(frame_data_chunks[0])) if frame_data_chunks else 0

        return PayloadPlan(
            variant=str(self._resolved_variant),
            profile=str(self._resolved_profile),
            net_bits=normalized,
            coded_bits=codeword_bits,
            interleaved_bits=codeword_bits,
            base_frame_data_chunks=[record.payload_bits for record in physical_block_records],
            replica_frame_data_chunks=replica_frame_data_chunks,
            frame_data_chunks=frame_data_chunks,
            replica_count=int(self.v5_block_replicas),
            message_frame_count=int(self.v5_outer_code_n),
            frame_count=int(len(physical_block_records)),
            frame_data_bits=int(block_payload_bit_length),
            frame_index_bits=0,
            pad_bits=0,
            ecc_meta={
                "requested_scheme": self.requested_ecc_scheme,
                "resolved_scheme": "v5_outer_code",
                "repetition": 1,
                "symbol_bits": int(self.v5_symbol_bits),
                "payload_symbols": int(self._v5_payload_symbol_count),
                "codeword_symbols": int(self.v5_outer_code_n),
                "nominal_codeword_symbols": int(self.v5_outer_code_n),
                "actual_codeword_symbols": int(self.v5_outer_code_n),
                "parity_symbols": int(self.v5_outer_code_n - self.v5_outer_code_k),
                "net_padding_bits": int(self._v5_net_padding_bits),
                "payload_bitwidth": int(self._v5_payload_bitwidth),
                "rs_backend_available": True,
                "fallback_reason": None,
                "coded_bit_length": len(codeword_bits),
                "requested_frame_data_bits": int(self.frame_data_bits),
                "effective_frame_data_bits": int(block_payload_bit_length),
            },
            interleave_meta={
                "enabled": False,
                "mode": str(interleave_plan.mode),
                "logical_symbol_count": int(interleave_plan.logical_symbol_count),
                "replicas": int(interleave_plan.replicas),
                "stride": int(interleave_plan.stride),
                "offset": int(interleave_plan.offset),
                "records": [
                    {
                        "physical_order": int(item.physical_order),
                        "logical_symbol_index": int(item.logical_symbol_index),
                        "replica_index": int(item.replica_index),
                    }
                    for item in interleave_plan.records
                ],
            },
            strategy_meta={
                "requested_variant": str(self.ac_variant),
                "resolved_variant": str(self._resolved_variant),
                "requested_profile": str(self.ac_profile),
                "resolved_profile": str(self._resolved_profile),
                "requested_replica_count": int(self.requested_replica_count),
                "resolved_replica_count": int(self.v5_block_replicas),
                "message_frame_count": int(self.v5_outer_code_n),
                "total_frame_count": int(len(physical_block_records)),
            },
            unit_kind="syncblock",
            symbol_count=int(self.v5_outer_code_n),
            outer_code_meta={
                "scheme": "gf16_syncblock",
                "field": f"gf{1 << int(self.v5_symbol_bits)}",
                "payload_symbol_bits": int(self.v5_symbol_bits),
                "payload_symbol_count": int(self._v5_payload_symbol_count),
                "payload_symbol_padding": int(self._v5_payload_symbol_padding),
                "outer_code_k": int(self.v5_outer_code_k),
                "outer_code_n": int(self.v5_outer_code_n),
                "block_replicas": int(self.v5_block_replicas),
                "anchor_length": int(self.v5_anchor_length),
                "block_payload_bit_length": int(block_payload_bit_length),
                "block_local_check_bits": int(self.v5_block_local_check_bits),
                "block_local_check_type": str(self.v5_block_local_check_type),
                "anchor_min_match_ratio": float(self.v5_anchor_min_match_ratio),
                "block_decode_mode": str(self.v5_block_decode_mode),
                "min_decode_symbols": int(self._v5_min_decode_symbols_effective),
            },
            logical_symbol_records=logical_symbol_records,
            physical_block_records=physical_block_records,
            block_count=int(len(physical_block_records)),
            block_anchor_length=int(self.v5_anchor_length),
            block_payload_bit_length=int(block_payload_bit_length),
            block_symbol_bits=int(self.v5_symbol_bits),
            block_local_check_bits=int(self.v5_block_local_check_bits),
            block_replicas=int(self.v5_block_replicas),
        )

    def _decode_v3_from_slot_bits(
        self,
        slot_bits: list[str],
        reference_plan: PayloadPlan,
    ) -> DecodedPayloadResult:
        if self._v3_outer_codec is None or self._v3_slot_codec is None:
            raise RuntimeError("short16_v3_del10 requires initialized V3 codecs.")
        if reference_plan.slot_records is None:
            raise ValueError("reference_plan.slot_records is required for short16_v3_del10.")

        expected_slot_count = int(reference_plan.slot_count)
        normalized_slots = [_coerce_bitstring(bits) for bits in slot_bits]
        if len(normalized_slots) < expected_slot_count:
            normalized_slots = normalized_slots + [""] * (expected_slot_count - len(normalized_slots))
        normalized_slots = normalized_slots[:expected_slot_count]

        exact_count = 0
        slot_candidate_groups: list[list[int]] = [[] for _ in range(int(reference_plan.symbol_count))]
        for record, raw_bits in zip(reference_plan.slot_records, normalized_slots):
            if len(raw_bits) != int(reference_plan.slot_bit_length):
                continue
            try:
                parsed = self._v3_slot_codec.parse_fixed_slot(record, raw_bits)
            except Exception:
                continue
            if not parsed.tag_ok or parsed.symbol_value is None:
                continue
            exact_count += 1
            slot_candidate_groups[int(record.symbol_index)].append(int(parsed.symbol_value))

        observed_symbols: list[int | None] = []
        agree_count = 0
        conflict_count = 0
        observed_count = 0
        symbol_summaries: list[dict[str, Any]] = []
        for symbol_index, values in enumerate(slot_candidate_groups):
            if not values:
                observed_symbols.append(None)
                symbol_summaries.append(
                    {
                        "symbol_index": int(symbol_index),
                        "status": "erasure",
                        "observed_values": [],
                        "resolved_value": None,
                    }
                )
                continue

            unique_values = sorted(set(int(value) for value in values))
            if len(unique_values) == 1:
                resolved_value = int(unique_values[0])
                observed_symbols.append(resolved_value)
                observed_count += 1
                if len(values) >= 2:
                    agree_count += 1
                    symbol_status = "replica_agree"
                else:
                    symbol_status = "single_replica"
                symbol_summaries.append(
                    {
                        "symbol_index": int(symbol_index),
                        "status": symbol_status,
                        "observed_values": [int(value) for value in values],
                        "resolved_value": int(resolved_value),
                    }
                )
                continue

            conflict_count += 1
            observed_symbols.append(None)
            symbol_summaries.append(
                {
                    "symbol_index": int(symbol_index),
                    "status": "replica_conflict",
                    "observed_values": [int(value) for value in values],
                    "resolved_value": None,
                }
            )

        decode = self._v3_outer_codec.decode_erasures(observed_symbols)
        strict_decode_ok = bool(
            decode.ok and observed_count >= int(self._v3_min_decode_symbols_effective)
        )
        recovered_net_bits: str | None = None
        reconstructed_codeword_bits = ""
        if decode.reconstructed_codeword_symbols is not None:
            reconstructed_codeword_bits = _symbols_to_bits(
                decode.reconstructed_codeword_symbols,
                self.v3_symbol_bits,
            )
        attempted_net_bits: str | None = None
        if decode.payload_symbols is not None:
            payload_symbols = list(decode.payload_symbols[: self._v3_payload_symbol_count])
            payload_bits = _symbols_to_bits(payload_symbols, self.v3_symbol_bits)
            attempted_net_bits = self._strip_v3_net_padding_bits(payload_bits)
        if strict_decode_ok:
            recovered_net_bits = attempted_net_bits
        else:
            recovered_net_bits = attempted_net_bits

        ecc_status = str(decode.status)
        if decode.ok and not strict_decode_ok:
            ecc_status = "insufficient_symbols_strict"

        observed_ratio = (
            float(observed_count / float(reference_plan.symbol_count))
            if int(reference_plan.symbol_count) > 0
            else 0.0
        )
        agree_ratio = (
            float(agree_count / float(reference_plan.symbol_count))
            if int(reference_plan.symbol_count) > 0
            else 0.0
        )
        conflict_ratio = (
            float(conflict_count / float(reference_plan.symbol_count))
            if int(reference_plan.symbol_count) > 0
            else 0.0
        )
        structure_score = (0.5 * observed_ratio) + (0.3 * agree_ratio) + (0.2 * (1.0 - conflict_ratio))
        coverage = (
            float(exact_count / float(expected_slot_count))
            if expected_slot_count > 0
            else 0.0
        )

        return DecodedPayloadResult(
            recovered_net_bits=recovered_net_bits,
            recovered_coded_bits=reconstructed_codeword_bits,
            recovered_interleaved_bits=reconstructed_codeword_bits,
            ecc_ok=bool(strict_decode_ok),
            ecc_residual=float(1.0 - observed_ratio),
            ecc_status=ecc_status,
            frame_data_coverage=float(coverage),
            selected_replica_index=None,
            replica_results=symbol_summaries,
            slot_exact_count=int(exact_count),
            segment_exact_count=0,
            symbol_observed_count=int(observed_count),
            symbol_agree_count=int(agree_count),
            symbol_conflict_count=int(conflict_count),
            structure_score=float(structure_score),
        )

    def _decode_v4_from_segment_bits(
        self,
        segment_bits: list[str],
        reference_plan: PayloadPlan,
    ) -> DecodedPayloadResult:
        if self._v4_outer_codec is None or self._v4_segment_codec is None:
            raise RuntimeError(f"{self._resolved_profile} requires initialized V4 codecs.")
        if reference_plan.segment_records is None:
            raise ValueError(f"reference_plan.segment_records is required for {self._resolved_profile}.")

        expected_segment_count = int(reference_plan.segment_count)
        normalized_segments = [_coerce_bitstring(bits) for bits in segment_bits]
        if len(normalized_segments) < expected_segment_count:
            normalized_segments = normalized_segments + [""] * (expected_segment_count - len(normalized_segments))
        normalized_segments = normalized_segments[:expected_segment_count]

        if str(reference_plan.profile).strip().lower() == "short16_v4_robustpair":
            logical_symbol_count = max(1, int(reference_plan.symbol_count))
            physical_exact_count = 0
            physical_soft_count = 0
            logical_exact_count = 0
            logical_soft_agree_count = 0
            conflict_count = 0
            physical_summaries: list[dict[str, Any]] = []
            grouped: dict[int, list[dict[str, Any]]] = {idx: [] for idx in range(logical_symbol_count)}

            for record, raw_bits in zip(reference_plan.segment_records, normalized_segments):
                summary = {
                    "segment_index": int(record.segment_index),
                    "symbol_index": int(record.symbol_index),
                    "replica_index": int(record.replica_index),
                    "lane_index": int(record.lane_index),
                    "status": "erasure",
                    "resolved_value": None,
                }
                if len(raw_bits) != int(reference_plan.segment_bit_length):
                    physical_summaries.append(summary)
                    continue
                try:
                    parsed = self._v4_segment_codec.parse_fixed_segment(record, raw_bits)
                except Exception:
                    summary["status"] = "parse_error"
                    physical_summaries.append(summary)
                    continue

                status = "erasure"
                if bool(parsed.segment_ok) and parsed.symbol_value is not None:
                    status = "exact"
                    physical_exact_count += 1
                elif (
                    parsed.symbol_value is not None
                    and float(parsed.pilot_match_rate) >= float(self.v4_soft_pilot_match_rate_min)
                    and float(parsed.check_match_rate) >= float(self.v4_soft_check_match_rate_min)
                ):
                    status = "soft_strong"
                    physical_soft_count += 1

                summary.update(
                    {
                        "status": status,
                        "resolved_value": int(parsed.symbol_value) if parsed.symbol_value is not None else None,
                        "pilot_match_rate": float(parsed.pilot_match_rate),
                        "check_match_rate": float(parsed.check_match_rate),
                    }
                )
                physical_summaries.append(summary)
                grouped[int(record.symbol_index)].append(
                    {
                        "record": record,
                        "parsed": parsed,
                        "status": status,
                    }
                )

            observed_symbols: list[int | None] = []
            logical_summaries: list[dict[str, Any]] = []
            observed_count = 0
            for symbol_index in range(logical_symbol_count):
                entries = list(grouped.get(symbol_index, []))
                exact_values = sorted(
                    {
                        int(entry["parsed"].symbol_value)
                        for entry in entries
                        if str(entry.get("status")) == "exact" and entry["parsed"].symbol_value is not None
                    }
                )
                soft_values = sorted(
                    {
                        int(entry["parsed"].symbol_value)
                        for entry in entries
                        if str(entry.get("status")) == "soft_strong" and entry["parsed"].symbol_value is not None
                    }
                )
                logical_status = "erasure"
                resolved_value: int | None = None
                if exact_values:
                    if len(exact_values) == 1:
                        resolved_value = int(exact_values[0])
                        logical_status = "exact"
                        logical_exact_count += 1
                    else:
                        logical_status = "conflict"
                        conflict_count += 1
                elif len(soft_values) == 1:
                    soft_support = sum(
                        1 for entry in entries
                        if str(entry.get("status")) == "soft_strong"
                        and entry["parsed"].symbol_value is not None
                        and int(entry["parsed"].symbol_value) == int(soft_values[0])
                    )
                    if soft_support >= 2:
                        resolved_value = int(soft_values[0])
                        logical_status = "soft_agree"
                        logical_soft_agree_count += 1
                elif len(soft_values) > 1:
                    logical_status = "conflict"
                    conflict_count += 1

                if resolved_value is not None:
                    observed_symbols.append(int(resolved_value))
                    observed_count += 1
                else:
                    observed_symbols.append(None)

                logical_summaries.append(
                    {
                        "symbol_index": int(symbol_index),
                        "status": logical_status,
                        "resolved_value": resolved_value,
                        "replicas": [
                            {
                                "segment_index": int(entry["record"].segment_index),
                                "replica_index": int(entry["record"].replica_index),
                                "status": str(entry.get("status")),
                                "symbol_value": (
                                    int(entry["parsed"].symbol_value)
                                    if entry["parsed"].symbol_value is not None
                                    else None
                                ),
                                "pilot_match_rate": float(entry["parsed"].pilot_match_rate),
                                "check_match_rate": float(entry["parsed"].check_match_rate),
                            }
                            for entry in entries
                        ],
                    }
                )

            decode = self._v4_outer_codec.decode_erasures(observed_symbols)
            strict_decode_ok = bool(
                decode.ok and observed_count >= int(self._v4_min_decode_symbols_effective)
            )
            reconstructed_codeword_bits = ""
            if decode.reconstructed_codeword_symbols is not None:
                reconstructed_codeword_bits = _symbols_to_bits(
                    decode.reconstructed_codeword_symbols,
                    self.v4_symbol_bits,
                )
            attempted_net_bits: str | None = None
            if decode.payload_symbols is not None:
                payload_symbols = list(decode.payload_symbols[: self._v4_payload_symbol_count])
                payload_bits = _symbols_to_bits(payload_symbols, self.v4_symbol_bits)
                attempted_net_bits = self._strip_v4_net_padding_bits(payload_bits)

            ecc_status = str(decode.status)
            if decode.ok and not strict_decode_ok:
                ecc_status = "insufficient_symbols_strict"

            observed_ratio = float(observed_count / float(logical_symbol_count)) if logical_symbol_count > 0 else 0.0
            exact_ratio = float(logical_exact_count / float(logical_symbol_count)) if logical_symbol_count > 0 else 0.0
            conflict_ratio = float(conflict_count / float(logical_symbol_count)) if logical_symbol_count > 0 else 0.0
            structure_score = (0.45 * observed_ratio) + (0.35 * exact_ratio) + (0.20 * (1.0 - conflict_ratio))

            return DecodedPayloadResult(
                recovered_net_bits=attempted_net_bits,
                recovered_coded_bits=reconstructed_codeword_bits,
                recovered_interleaved_bits=reconstructed_codeword_bits,
                ecc_ok=bool(strict_decode_ok),
                ecc_residual=float(1.0 - observed_ratio),
                ecc_status=ecc_status,
                frame_data_coverage=float(observed_ratio),
                selected_replica_index=None,
                replica_results=logical_summaries,
                slot_exact_count=0,
                segment_exact_count=int(physical_exact_count),
                segment_soft_count=int(physical_soft_count),
                symbol_observed_count=int(observed_count),
                symbol_agree_count=int(logical_soft_agree_count),
                symbol_conflict_count=int(conflict_count),
                logical_exact_count=int(logical_exact_count),
                logical_soft_agree_count=int(logical_soft_agree_count),
                structure_score=float(structure_score),
            )

        observed_symbols: list[int | None] = []
        exact_count = 0
        segment_summaries: list[dict[str, Any]] = []
        for record, raw_bits in zip(reference_plan.segment_records, normalized_segments):
            if len(raw_bits) != int(reference_plan.segment_bit_length):
                observed_symbols.append(None)
                segment_summaries.append(
                    {
                        "segment_index": int(record.segment_index),
                        "symbol_index": int(record.symbol_index),
                        "status": "erasure",
                        "resolved_value": None,
                    }
                )
                continue
            try:
                parsed = self._v4_segment_codec.parse_fixed_segment(record, raw_bits)
            except Exception:
                observed_symbols.append(None)
                segment_summaries.append(
                    {
                        "segment_index": int(record.segment_index),
                        "symbol_index": int(record.symbol_index),
                        "status": "parse_error",
                        "resolved_value": None,
                    }
                )
                continue
            if bool(parsed.segment_ok) and parsed.symbol_value is not None:
                observed_symbols.append(int(parsed.symbol_value))
                exact_count += 1
                segment_summaries.append(
                    {
                        "segment_index": int(record.segment_index),
                        "symbol_index": int(record.symbol_index),
                        "status": "exact",
                        "resolved_value": int(parsed.symbol_value),
                    }
                )
            else:
                observed_symbols.append(None)
                segment_summaries.append(
                    {
                        "segment_index": int(record.segment_index),
                        "symbol_index": int(record.symbol_index),
                        "status": "erasure",
                        "resolved_value": None,
                    }
                )

        decode = self._v4_outer_codec.decode_erasures(observed_symbols)
        observed_count = sum(1 for symbol in observed_symbols if symbol is not None)
        strict_decode_ok = bool(
            decode.ok and observed_count >= int(self._v4_min_decode_symbols_effective)
        )
        recovered_net_bits: str | None = None
        reconstructed_codeword_bits = ""
        if decode.reconstructed_codeword_symbols is not None:
            reconstructed_codeword_bits = _symbols_to_bits(
                decode.reconstructed_codeword_symbols,
                self.v4_symbol_bits,
            )
        attempted_net_bits: str | None = None
        if decode.payload_symbols is not None:
            payload_symbols = list(decode.payload_symbols[: self._v4_payload_symbol_count])
            payload_bits = _symbols_to_bits(payload_symbols, self.v4_symbol_bits)
            attempted_net_bits = self._strip_v4_net_padding_bits(payload_bits)
        if strict_decode_ok:
            recovered_net_bits = attempted_net_bits
        else:
            recovered_net_bits = attempted_net_bits

        ecc_status = str(decode.status)
        if decode.ok and not strict_decode_ok:
            ecc_status = "insufficient_symbols_strict"

        exact_ratio = (
            float(exact_count / float(reference_plan.segment_count))
            if int(reference_plan.segment_count) > 0
            else 0.0
        )
        return DecodedPayloadResult(
            recovered_net_bits=recovered_net_bits,
            recovered_coded_bits=reconstructed_codeword_bits,
            recovered_interleaved_bits=reconstructed_codeword_bits,
            ecc_ok=bool(strict_decode_ok),
            ecc_residual=float(1.0 - exact_ratio),
            ecc_status=ecc_status,
            frame_data_coverage=float(exact_ratio),
            selected_replica_index=None,
            replica_results=segment_summaries,
            slot_exact_count=0,
            segment_exact_count=int(exact_count),
            segment_soft_count=0,
            symbol_observed_count=int(observed_count),
            symbol_agree_count=0,
            symbol_conflict_count=0,
            logical_exact_count=int(observed_count),
            logical_soft_agree_count=0,
            structure_score=float(exact_ratio),
        )

    def _decode_v5_from_blocks(
        self,
        block_results: list[dict[str, Any] | DetectedBlockResultV5],
        reference_plan: PayloadPlan,
    ) -> DecodedPayloadResult:
        if self._v5_outer_codec is None:
            raise RuntimeError("short16_v5_syncblock requires initialized V5 codecs.")
        if reference_plan.logical_symbol_records is None or reference_plan.physical_block_records is None:
            raise ValueError("reference_plan logical/physical V5 records are required.")

        by_block_index: dict[int, dict[str, Any]] = {}
        for item in block_results:
            if isinstance(item, DetectedBlockResultV5):
                normalized = {
                    "expected_block_index": int(item.expected_block_index),
                    "logical_symbol_index": int(item.logical_symbol_index),
                    "replica_index": int(item.replica_index),
                    "final_status": str(item.final_status),
                    "recovered_symbol_value": item.recovered_symbol_value,
                    "block_decode": item.block_decode,
                }
            else:
                normalized = dict(item)
            by_block_index[int(normalized.get("expected_block_index", normalized.get("block_index", -1)))] = normalized

        exact_block_count = 0
        erasure_block_count = 0
        block_summaries: list[dict[str, Any]] = []
        for record in reference_plan.physical_block_records:
            item = by_block_index.get(int(record.block_index), {})
            status = str(item.get("final_status", "erasure"))
            recovered_symbol_value = item.get("recovered_symbol_value")
            if status == "exact" and recovered_symbol_value is not None:
                exact_block_count += 1
            else:
                erasure_block_count += 1
            block_summaries.append(
                {
                    "block_index": int(record.block_index),
                    "logical_symbol_index": int(record.logical_symbol_index),
                    "replica_index": int(record.replica_index),
                    "status": status,
                    "recovered_symbol_value": (
                        int(recovered_symbol_value) if recovered_symbol_value is not None else None
                    ),
                    "selected_anchor": item.get("selected_anchor"),
                    "anchor_score": item.get("anchor_score"),
                    "block_decode": item.get("block_decode"),
                }
            )

        observed_symbols: list[int | None] = [None] * int(len(reference_plan.logical_symbol_records))
        symbol_aggregation: list[dict[str, Any]] = []
        exact_symbol_count = 0
        erasure_symbol_count = 0

        for logical_record in reference_plan.logical_symbol_records:
            exact_values: list[int] = []
            replica_summaries: list[dict[str, Any]] = []
            for block_index in logical_record.replica_block_indices:
                item = by_block_index.get(int(block_index), {})
                status = str(item.get("final_status", "erasure"))
                recovered_symbol_value = item.get("recovered_symbol_value")
                if status == "exact" and recovered_symbol_value is not None:
                    exact_values.append(int(recovered_symbol_value))
                replica_summaries.append(
                    {
                        "block_index": int(block_index),
                        "status": status,
                        "recovered_symbol_value": (
                            int(recovered_symbol_value) if recovered_symbol_value is not None else None
                        ),
                    }
                )

            resolved_value: int | None = None
            status = "erasure"
            unique_exact_values = sorted(set(int(value) for value in exact_values))
            if len(unique_exact_values) == 1:
                resolved_value = int(unique_exact_values[0])
                observed_symbols[int(logical_record.symbol_index)] = int(resolved_value)
                status = "exact"
                exact_symbol_count += 1
            else:
                erasure_symbol_count += 1
                if len(unique_exact_values) > 1:
                    status = "conflict"

            symbol_aggregation.append(
                {
                    "symbol_index": int(logical_record.symbol_index),
                    "expected_symbol_value": int(logical_record.symbol_value),
                    "status": status,
                    "resolved_value": resolved_value,
                    "replicas": replica_summaries,
                }
            )

        decode = self._v5_outer_codec.decode_erasures(observed_symbols)
        reconstructed_codeword_bits = ""
        if decode.reconstructed_codeword_symbols is not None:
            reconstructed_codeword_bits = _symbols_to_bits(
                decode.reconstructed_codeword_symbols,
                self.v5_symbol_bits,
            )

        attempted_net_bits: str | None = None
        if decode.payload_symbols is not None:
            payload_symbols = list(decode.payload_symbols[: self._v5_payload_symbol_count])
            payload_bits = _symbols_to_bits(payload_symbols, self.v5_symbol_bits)
            attempted_net_bits = self._strip_v5_net_padding_bits(payload_bits)

        required_symbol_count = int(self._v5_min_decode_symbols_effective)
        if self.robust_ablation == "no_outer":
            required_symbol_count = int(len(reference_plan.logical_symbol_records))
        strict_decode_ok = bool(decode.ok and exact_symbol_count >= int(required_symbol_count))
        structure_score = (
            float(exact_symbol_count / float(max(1, len(reference_plan.logical_symbol_records))))
            + float(exact_block_count / float(max(1, len(reference_plan.physical_block_records))))
        ) / 2.0
        outer_code_decode = {
            "status": str(decode.status),
            "ok": bool(decode.ok),
            "strict_ok": bool(strict_decode_ok),
            "observed_symbol_count": int(decode.observed_symbol_count),
            "required_symbol_count": int(required_symbol_count),
            "robust_ablation": str(self.robust_ablation),
            "payload_symbols": [int(symbol) for symbol in decode.payload_symbols] if decode.payload_symbols is not None else None,
            "reconstructed_codeword_symbols": [
                int(symbol) for symbol in decode.reconstructed_codeword_symbols
            ] if decode.reconstructed_codeword_symbols is not None else None,
        }

        ecc_status = str(decode.status)
        if decode.ok and not strict_decode_ok:
            ecc_status = (
                "outer_disabled_requires_all_symbols"
                if self.robust_ablation == "no_outer"
                else "insufficient_symbols_strict"
            )

        return DecodedPayloadResult(
            recovered_net_bits=attempted_net_bits,
            recovered_coded_bits=reconstructed_codeword_bits,
            recovered_interleaved_bits=reconstructed_codeword_bits,
            ecc_ok=bool(strict_decode_ok),
            ecc_residual=float(1.0 - structure_score),
            ecc_status=ecc_status,
            frame_data_coverage=float(exact_block_count / float(max(1, len(reference_plan.physical_block_records)))),
            selected_replica_index=None,
            replica_results=None,
            symbol_observed_count=int(exact_symbol_count),
            logical_exact_count=int(exact_symbol_count),
            symbol_conflict_count=int(sum(1 for item in symbol_aggregation if str(item["status"]) == "conflict")),
            structure_score=float(structure_score),
            exact_block_count=int(exact_block_count),
            erasure_block_count=int(erasure_block_count),
            exact_symbol_count=int(exact_symbol_count),
            erasure_symbol_count=int(erasure_symbol_count),
            outer_decode_success=bool(strict_decode_ok),
            block_results=block_summaries,
            symbol_aggregation=symbol_aggregation,
            outer_code_decode=outer_code_decode,
        )

    def build_plan(self, net_bits: str | list[int] | tuple[int, ...]) -> PayloadPlan:
        normalized = _coerce_bitstring(net_bits)
        if len(normalized) != self.net_secret_bit_length:
            raise ValueError(
                f"net_bits length ({len(normalized)}) must equal "
                f"net_secret_bit_length ({self.net_secret_bit_length})."
            )

        if self._resolved_profile in {"short16_v5_syncblock", "short16_v6_syncblock"}:
            return self._build_v5_syncblock_plan(normalized)

        if self._resolved_profile == "short16_v4_robustpair":
            return self._build_v4_robustpair_plan(normalized)

        if self._resolved_profile == "short16_v4_segmented":
            return self._build_v4_plan(normalized)

        if self._resolved_profile == "short16_v3_del10":
            return self._build_v3_plan(normalized)

        if self._resolved_profile == "raw_bits" and self._resolved_ecc_scheme == "none":
            return PayloadPlan(
                variant=str(self._resolved_variant),
                profile=str(self._resolved_profile),
                net_bits=normalized,
                coded_bits=normalized,
                interleaved_bits=normalized,
                base_frame_data_chunks=[normalized],
                replica_frame_data_chunks=[[normalized]],
                frame_data_chunks=[normalized],
                replica_count=1,
                message_frame_count=1,
                frame_count=1,
                frame_data_bits=len(normalized),
                frame_index_bits=0,
                pad_bits=0,
                ecc_meta={
                    "requested_scheme": self.requested_ecc_scheme,
                    "resolved_scheme": self._resolved_ecc_scheme,
                    "repetition": int(self.ecc_repetition),
                    "symbol_bits": int(self._rs_symbol_bits),
                    "payload_symbols": int(self._rs_payload_symbols),
                    "codeword_symbols": 0,
                    "nominal_codeword_symbols": int(self._rs_codeword_symbols),
                    "actual_codeword_symbols": 0,
                    "parity_symbols": 0,
                    "net_padding_bits": 0,
                    "payload_bitwidth": int(len(normalized)),
                    "rs_backend_available": bool(self._rs is not None),
                    "fallback_reason": self._rs_error,
                    "coded_bit_length": len(normalized),
                    "requested_frame_data_bits": int(self.frame_data_bits),
                    "effective_frame_data_bits": int(len(normalized)),
                },
                interleave_meta={
                    "enabled": False,
                    "stride": 1,
                    "length": int(len(normalized)),
                    "order": list(range(len(normalized))),
                },
                strategy_meta={
                    "requested_variant": str(self.ac_variant),
                    "resolved_variant": str(self._resolved_variant),
                    "requested_profile": str(self.ac_profile),
                    "resolved_profile": str(self._resolved_profile),
                    "requested_replica_count": int(self.requested_replica_count),
                    "resolved_replica_count": 1,
                    "message_frame_count": 1,
                    "total_frame_count": 1,
                    "single_payload_frame": True,
                },
            )

        coded_bits = self._encode_ecc(normalized)
        interleaved_bits, interleave_meta = self._interleave(coded_bits)
        effective_frame_data_bits = self._choose_effective_frame_data_bits(len(interleaved_bits))
        frame_count = max(1, math.ceil(len(interleaved_bits) / float(effective_frame_data_bits)))
        frame_index_bits = 0 if frame_count <= 1 else int((frame_count - 1).bit_length())
        padded_length = frame_count * effective_frame_data_bits
        pad_bits = padded_length - len(interleaved_bits)
        padded_bits = interleaved_bits + ("0" * pad_bits)
        base_chunks = [
            padded_bits[idx: idx + effective_frame_data_bits]
            for idx in range(0, len(padded_bits), effective_frame_data_bits)
        ]
        replica_chunks = [list(base_chunks) for _ in range(self._resolved_replica_count)]
        chunks = [chunk for replica in replica_chunks for chunk in replica]
        total_frame_count = int(len(chunks))
        total_frame_index_bits = 0 if total_frame_count <= 1 else int((total_frame_count - 1).bit_length())

        return PayloadPlan(
            variant=str(self._resolved_variant),
            profile=str(self._resolved_profile),
            net_bits=normalized,
            coded_bits=coded_bits,
            interleaved_bits=interleaved_bits,
            base_frame_data_chunks=base_chunks,
            replica_frame_data_chunks=replica_chunks,
            frame_data_chunks=chunks,
            replica_count=int(self._resolved_replica_count),
            message_frame_count=int(frame_count),
            frame_count=int(total_frame_count),
            frame_data_bits=int(effective_frame_data_bits),
            frame_index_bits=int(total_frame_index_bits),
            pad_bits=int(pad_bits),
            ecc_meta={
                "requested_scheme": self.requested_ecc_scheme,
                "resolved_scheme": self._resolved_ecc_scheme,
                "repetition": int(self.ecc_repetition),
                "symbol_bits": int(self._rs_symbol_bits),
                "payload_symbols": int(self._rs_payload_symbols),
                "codeword_symbols": int(len(coded_bits) // self._rs_symbol_bits) if self._rs_symbol_bits > 0 else 0,
                "nominal_codeword_symbols": int(self._rs_codeword_symbols),
                "actual_codeword_symbols": int(len(coded_bits) // self._rs_symbol_bits) if self._rs_symbol_bits > 0 else 0,
                "parity_symbols": int(
                    max(
                        0,
                        (len(coded_bits) // self._rs_symbol_bits) - self._rs_payload_symbols,
                    )
                ) if self._rs_symbol_bits > 0 else 0,
                "net_padding_bits": int(self._net_padding_bits),
                "payload_bitwidth": int(self._payload_bitwidth),
                "rs_backend_available": bool(self._rs is not None),
                "fallback_reason": self._rs_error,
                "coded_bit_length": len(coded_bits),
                "requested_frame_data_bits": int(self.frame_data_bits),
                "effective_frame_data_bits": int(effective_frame_data_bits),
            },
            interleave_meta=interleave_meta,
            strategy_meta={
                "requested_variant": str(self.ac_variant),
                "resolved_variant": str(self._resolved_variant),
                "requested_profile": str(self.ac_profile),
                "resolved_profile": str(self._resolved_profile),
                "requested_replica_count": int(self.requested_replica_count),
                "resolved_replica_count": int(self._resolved_replica_count),
                "message_frame_count": int(frame_count),
                "total_frame_count": int(total_frame_count),
            },
        )

    def decode_from_chunks(
        self,
        frame_data_chunks: list[str],
        reference_plan: PayloadPlan,
    ) -> DecodedPayloadResult:
        if str(reference_plan.unit_kind).strip().lower() == "syncblock":
            return self._decode_v5_from_blocks(frame_data_chunks, reference_plan)
        if str(reference_plan.unit_kind).strip().lower() == "segment":
            return self._decode_v4_from_segment_bits(frame_data_chunks, reference_plan)
        if str(reference_plan.unit_kind).strip().lower() == "slot":
            return self._decode_v3_from_slot_bits(frame_data_chunks, reference_plan)

        recovered_chunks = [_coerce_bitstring(chunk) for chunk in frame_data_chunks]
        expected_frame_count = int(reference_plan.frame_count)
        if len(recovered_chunks) < expected_frame_count:
            recovered_chunks = recovered_chunks + [""] * (expected_frame_count - len(recovered_chunks))
        recovered_chunks = recovered_chunks[:expected_frame_count]

        if int(reference_plan.replica_count) <= 1:
            return self._decode_single_message_chunks(recovered_chunks, reference_plan)

        frames_per_replica = max(1, int(reference_plan.message_frame_count))
        replica_results: list[dict[str, Any]] = []
        best_result: DecodedPayloadResult | None = None
        best_rank: tuple[int, float, float] | None = None

        for replica_index in range(int(reference_plan.replica_count)):
            start = int(replica_index * frames_per_replica)
            end = int(start + frames_per_replica)
            replica_chunks = recovered_chunks[start:end]
            decoded = self._decode_single_message_chunks(replica_chunks, reference_plan)
            replica_results.append(
                {
                    "replica_index": int(replica_index),
                    "recovered_net_bits": decoded.recovered_net_bits,
                    "ecc_ok": bool(decoded.ecc_ok),
                    "ecc_status": str(decoded.ecc_status),
                    "ecc_residual": float(decoded.ecc_residual),
                    "frame_data_coverage": float(decoded.frame_data_coverage),
                }
            )
            rank = (
                int(bool(decoded.ecc_ok)),
                float(decoded.frame_data_coverage),
                -float(decoded.ecc_residual),
            )
            if best_result is None or rank > best_rank:
                best_result = decoded
                best_rank = rank

        payload_candidates = [
            str(item["recovered_net_bits"])
            for item in replica_results
            if isinstance(item.get("recovered_net_bits"), str)
            and len(str(item["recovered_net_bits"])) == self.net_secret_bit_length
        ]
        selected_bits: str | None = None
        selected_replica_index: int | None = None
        selected_status = "no_replicas_recovered"
        selected_residual = 1.0

        if payload_candidates:
            if len(set(payload_candidates)) == 1:
                selected_bits = payload_candidates[0]
            else:
                selected_bits = self._bitwise_vote_payloads(payload_candidates)
            for item in replica_results:
                if item["recovered_net_bits"] == selected_bits:
                    selected_replica_index = int(item["replica_index"])
                    selected_status = "ok" if bool(item["ecc_ok"]) else "partial"
                    selected_residual = float(item["ecc_residual"])
                    break
            if selected_replica_index is None:
                selected_status = "partial"
                selected_residual = min(float(item["ecc_residual"]) for item in replica_results)

        if best_result is None:
            return DecodedPayloadResult(
                recovered_net_bits=None,
                recovered_coded_bits="",
                recovered_interleaved_bits="",
                ecc_ok=False,
                ecc_residual=1.0,
                ecc_status="no_replicas_recovered",
                frame_data_coverage=0.0,
                selected_replica_index=None,
                replica_results=replica_results,
            )

        selected_ecc_ok = any(
            bool(item["ecc_ok"]) and item["recovered_net_bits"] == selected_bits
            for item in replica_results
        ) if selected_bits is not None else False
        coverage = max(float(item["frame_data_coverage"]) for item in replica_results) if replica_results else 0.0
        return DecodedPayloadResult(
            recovered_net_bits=selected_bits,
            recovered_coded_bits=best_result.recovered_coded_bits,
            recovered_interleaved_bits=best_result.recovered_interleaved_bits,
            ecc_ok=bool(selected_ecc_ok),
            ecc_residual=float(selected_residual),
            ecc_status=str(selected_status),
            frame_data_coverage=float(coverage),
            selected_replica_index=selected_replica_index,
            replica_results=replica_results,
        )
