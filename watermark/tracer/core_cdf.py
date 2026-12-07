from __future__ import annotations

import math
from typing import List, Tuple


class FixedPointCDF:
    @staticmethod
    def build(probs: List[float], width: int) -> List[int]:
        """
        Build fixed-point integer CDF on [0, width].
        Returns cdf of length M+1:
          - cdf[0] = 0
          - cdf[-1] = width
          - monotone non-decreasing
        """
        M = len(probs)
        if M <= 0:
            raise ValueError("probs must be non-empty")
        if width <= 0:
            raise ValueError("width must be positive")

        cleaned = [max(0.0, float(p)) for p in probs]
        total = sum(cleaned)
        if total <= 0.0:
            raise ValueError("sum(probs) must be positive")
        norm = [p / total for p in cleaned]

        cdf: List[int] = [0]
        c = 0.0
        for i, p in enumerate(norm):
            c += p
            if i == M - 1:
                boundary = width
            else:
                boundary = int(math.floor(width * c))
                boundary = max(boundary, cdf[-1])
                boundary = min(boundary, width)
            cdf.append(boundary)

        cdf[-1] = width
        if len(cdf) != M + 1:
            raise RuntimeError(f"CDF length mismatch: {len(cdf)} != {M + 1}")
        if cdf[0] != 0 or cdf[-1] != width:
            raise RuntimeError(f"CDF endpoints invalid: cdf0={cdf[0]} cdfN={cdf[-1]} width={width}")
        for i in range(M):
            if cdf[i + 1] < cdf[i]:
                raise RuntimeError(f"CDF not monotone at i={i}: {cdf[i]} -> {cdf[i + 1]}")
        return cdf

    @staticmethod
    def bucket_range(base_left: int, cdf: List[int], b: int) -> Tuple[int, int]:
        return int(base_left + cdf[b]), int(base_left + cdf[b + 1])

    @staticmethod
    def locate_by_value(base_left: int, cdf: List[int], value: int) -> Tuple[int, int, int]:
        off = int(value - base_left)
        M = len(cdf) - 1
        for b in range(M):
            if cdf[b] <= off < cdf[b + 1]:
                l = int(base_left + cdf[b])
                r = int(base_left + cdf[b + 1])
                return int(b), l, r
        raise RuntimeError("Failed to locate value in CDF bucket ranges.")

