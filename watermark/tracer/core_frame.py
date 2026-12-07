from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Sequence


class FrameCodec:
    def __init__(self, prefix_bits: Sequence[int], length_bits: int, crc_bits: int, pad_bit: int = 0):
        if length_bits <= 0:
            raise ValueError("length_bits must be positive")
        if crc_bits not in (8, 16, 24, 32):
            raise ValueError("crc_bits must be one of {8,16,24,32}")
        if int(pad_bit) not in (0, 1):
            raise ValueError("pad_bit must be 0 or 1")
        self.prefix_bits = [int(x) for x in prefix_bits]
        self.length_bits = int(length_bits)
        self.crc_bits = int(crc_bits)
        self.pad_bit = int(pad_bit)

    @staticmethod
    def bits_to_bitstring(bits: Sequence[int]) -> str:
        return "".join("1" if int(b) else "0" for b in bits)

    @staticmethod
    def bitstring_to_bits(s: str) -> List[int]:
        if any(ch not in "01" for ch in s):
            raise ValueError("bitstring must only contain '0' and '1'")
        return [1 if ch == "1" else 0 for ch in s]

    @staticmethod
    def int_to_bits(value: int, width: int) -> List[int]:
        if value < 0 or value >= (1 << width):
            raise ValueError(f"value={value} cannot be represented with width={width} bits")
        return [(value >> (width - 1 - i)) & 1 for i in range(width)]

    @staticmethod
    def bits_to_int_msb(bits: Sequence[int]) -> int:
        v = 0
        for b in bits:
            v = (v << 1) | (int(b) & 1)
        return v

    def compute_crc_bits(self, payload_bits: Sequence[int]) -> List[int]:
        payload_str = self.bits_to_bitstring(payload_bits)
        digest = hashlib.sha256(payload_str.encode("ascii")).digest()
        nbytes = self.crc_bits // 8
        crc_value = int.from_bytes(digest[:nbytes], byteorder="big", signed=False)
        return self.int_to_bits(crc_value, self.crc_bits)

    def build_frame(self, payload_bits: Sequence[int]) -> List[int]:
        payload = [int(x) for x in payload_bits]
        len_bits = self.int_to_bits(len(payload), self.length_bits)
        crc_bits = self.compute_crc_bits(payload)
        return list(self.prefix_bits) + len_bits + payload + crc_bits

    def parse_bitstream(self, bitstring: str) -> Dict[str, Any]:
        prefix = self.bits_to_bitstring(self.prefix_bits)
        prefix_len = len(prefix)
        L_bits = self.length_bits
        crc_bits = self.crc_bits
        frame_min = prefix_len + L_bits + crc_bits

        candidates: List[Dict[str, Any]] = []
        start = 0
        while True:
            idx = bitstring.find(prefix, start)
            if idx < 0:
                break

            after_prefix = idx + prefix_len
            if len(bitstring) < after_prefix + L_bits + crc_bits:
                candidates.append({
                    "start_bit": idx,
                    "status": "prefix_found_but_header_incomplete",
                })
                break

            length_bits_str = bitstring[after_prefix: after_prefix + L_bits]
            payload_len = int(length_bits_str, 2)
            payload_start = after_prefix + L_bits
            payload_end = payload_start + payload_len
            crc_end = payload_end + crc_bits

            if len(bitstring) < crc_end:
                candidates.append({
                    "start_bit": idx,
                    "status": "prefix_and_length_found_but_frame_incomplete",
                    "declared_payload_bits": payload_len,
                    "needed_total_bits": prefix_len + L_bits + payload_len + crc_bits,
                })
                start = idx + 1
                continue

            payload = bitstring[payload_start:payload_end]
            crc_obs = bitstring[payload_end:crc_end]
            crc_exp = self.bits_to_bitstring(self.compute_crc_bits(self.bitstring_to_bits(payload)))
            crc_ok = (crc_obs == crc_exp)
            crc_match_bits = sum(1 for obs, exp in zip(crc_obs, crc_exp) if obs == exp)
            crc_match_rate = float(crc_match_bits / crc_bits) if crc_bits > 0 else 0.0
            candidates.append({
                "start_bit": idx,
                "status": "ok" if crc_ok else "crc_mismatch",
                "declared_payload_bits": payload_len,
                "frame_total_bits": prefix_len + L_bits + payload_len + crc_bits,
                "payload_bits": payload,
                "crc_observed": crc_obs,
                "crc_expected": crc_exp,
                "crc_ok": crc_ok,
                "crc_match_bits": int(crc_match_bits),
                "crc_match_rate": float(crc_match_rate),
                "prefix_bits": prefix,
                "length_bits": length_bits_str,
            })
            start = idx + 1

        best_valid = None
        for cand in candidates:
            if cand.get("crc_ok") is True:
                best_valid = cand
                break
        best_any = candidates[0] if candidates else None

        status_counts: Dict[str, int] = {}
        for cand in candidates:
            s = str(cand.get("status", "unknown"))
            status_counts[s] = int(status_counts.get(s, 0) + 1)

        return {
            "prefix_len": prefix_len,
            "length_bits": L_bits,
            "crc_bits": crc_bits,
            "frame_min_bits": frame_min,
            "candidates": candidates,
            "status_counts": status_counts,
            "num_candidates": len(candidates),
            "best_valid": best_valid,
            "best_any": best_any,
            "best": best_valid,
        }
