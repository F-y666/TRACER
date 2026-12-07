from __future__ import annotations

from dataclasses import dataclass


GF16_PRIMITIVE_POLY = 0b10011
GF16_FIELD_SIZE = 16
GF16_MASK = GF16_FIELD_SIZE - 1
GF256_PRIMITIVE_POLY = 0b100011101


def gf16_add(a: int, b: int) -> int:
    return int(a) ^ int(b)


def gf16_mul(a: int, b: int) -> int:
    x = int(a) & GF16_MASK
    y = int(b) & GF16_MASK
    out = 0
    while y:
        if y & 1:
            out ^= x
        y >>= 1
        x <<= 1
        if x & GF16_FIELD_SIZE:
            x ^= GF16_PRIMITIVE_POLY
    return out & GF16_MASK


def gf16_pow(a: int, exponent: int) -> int:
    if exponent < 0:
        raise ValueError("GF(16) exponent must be non-negative.")
    result = 1
    base = int(a) & GF16_MASK
    power = int(exponent)
    while power > 0:
        if power & 1:
            result = gf16_mul(result, base)
        base = gf16_mul(base, base)
        power >>= 1
    return result


def gf16_inv(a: int) -> int:
    value = int(a) & GF16_MASK
    if value == 0:
        raise ZeroDivisionError("GF(16) inverse is undefined for zero.")
    # In GF(16), a^(2^4 - 2) == a^-1.
    return gf16_pow(value, 14)


def gf16_div(a: int, b: int) -> int:
    return gf16_mul(int(a), gf16_inv(int(b)))


def gf16_poly_eval(coefficients: list[int], x: int) -> int:
    acc = 0
    power = 1
    for coeff in coefficients:
        acc = gf16_add(acc, gf16_mul(int(coeff), power))
        power = gf16_mul(power, int(x))
    return acc


def _solve_linear_system_gf16(matrix: list[list[int]], vector: list[int]) -> list[int]:
    if len(matrix) != len(vector):
        raise ValueError("GF(16) system must be square.")
    n = len(matrix)
    aug = [list(row) + [int(vector[idx]) & GF16_MASK] for idx, row in enumerate(matrix)]

    pivot_row = 0
    for col in range(n):
        pivot = None
        for row in range(pivot_row, n):
            if aug[row][col] != 0:
                pivot = row
                break
        if pivot is None:
            continue

        if pivot != pivot_row:
            aug[pivot_row], aug[pivot] = aug[pivot], aug[pivot_row]

        inv_pivot = gf16_inv(aug[pivot_row][col])
        aug[pivot_row] = [gf16_mul(value, inv_pivot) for value in aug[pivot_row]]

        for row in range(n):
            if row == pivot_row:
                continue
            factor = aug[row][col]
            if factor == 0:
                continue
            aug[row] = [
                gf16_add(aug[row][idx], gf16_mul(factor, aug[pivot_row][idx]))
                for idx in range(n + 1)
            ]
        pivot_row += 1
        if pivot_row >= n:
            break

    if pivot_row != n:
        raise ValueError("GF(16) matrix is singular.")
    return [int(aug[row][n]) & GF16_MASK for row in range(n)]


@dataclass
class OuterCodeDecodeResult:
    payload_symbols: list[int] | None
    reconstructed_codeword_symbols: list[int] | None
    ok: bool
    status: str
    observed_symbol_count: int


def _primitive_poly_for_symbol_bits(symbol_bits: int) -> int:
    if int(symbol_bits) == 4:
        return int(GF16_PRIMITIVE_POLY)
    if int(symbol_bits) == 8:
        return int(GF256_PRIMITIVE_POLY)
    raise ValueError("Only GF(16) and GF(256) are supported by the V5 prototype.")


class GF2mOuterCodec:
    """Small GF(2^m) evaluation code for deterministic erasure recovery."""

    def __init__(
        self,
        payload_symbols: int,
        codeword_symbols: int,
        *,
        symbol_bits: int = 4,
        primitive_poly: int | None = None,
    ) -> None:
        self.payload_symbols = int(payload_symbols)
        self.codeword_symbols = int(codeword_symbols)
        self.symbol_bits = int(symbol_bits)
        if self.symbol_bits <= 0:
            raise ValueError("symbol_bits must be positive.")
        self.field_size = int(1 << self.symbol_bits)
        self.mask = int(self.field_size - 1)
        self.primitive_poly = int(
            _primitive_poly_for_symbol_bits(self.symbol_bits)
            if primitive_poly is None
            else primitive_poly
        )
        if self.payload_symbols <= 0:
            raise ValueError("payload_symbols must be positive.")
        if self.codeword_symbols < self.payload_symbols:
            raise ValueError("codeword_symbols must be >= payload_symbols.")
        if self.codeword_symbols > self.mask:
            raise ValueError(
                f"GF(2^{self.symbol_bits}) evaluation points are limited to {self.mask} non-zero symbols."
            )
        # Fixed points keep encoding deterministic across runs.
        self.evaluation_points = self._build_evaluation_points()[: self.codeword_symbols]

    def _mul(self, a: int, b: int) -> int:
        x = int(a) & self.mask
        y = int(b) & self.mask
        out = 0
        while y:
            if y & 1:
                out ^= x
            y >>= 1
            x <<= 1
            if x & self.field_size:
                x ^= self.primitive_poly
        return out & self.mask

    def _pow(self, a: int, exponent: int) -> int:
        if exponent < 0:
            raise ValueError("GF exponent must be non-negative.")
        result = 1
        base = int(a) & self.mask
        power = int(exponent)
        while power > 0:
            if power & 1:
                result = self._mul(result, base)
            base = self._mul(base, base)
            power >>= 1
        return result

    def _inv(self, a: int) -> int:
        value = int(a) & self.mask
        if value == 0:
            raise ZeroDivisionError("GF inverse is undefined for zero.")
        return self._pow(value, self.field_size - 2)

    def _poly_eval(self, coefficients: list[int], x: int) -> int:
        acc = 0
        power = 1
        for coeff in coefficients:
            acc ^= self._mul(int(coeff), power)
            power = self._mul(power, int(x))
        return acc & self.mask

    def _build_evaluation_points(self) -> list[int]:
        points: list[int] = []
        value = 1
        seen: set[int] = set()
        for _ in range(self.mask):
            if int(value) not in seen:
                points.append(int(value))
                seen.add(int(value))
            value = self._mul(value, 2)
        for value in range(1, self.field_size):
            if int(value) not in seen:
                points.append(int(value))
        return points

    def _solve_linear_system(self, matrix: list[list[int]], vector: list[int]) -> list[int]:
        if len(matrix) != len(vector):
            raise ValueError("GF system must be square.")
        n = len(matrix)
        aug = [list(row) + [int(vector[idx]) & self.mask] for idx, row in enumerate(matrix)]

        pivot_row = 0
        for col in range(n):
            pivot = None
            for row in range(pivot_row, n):
                if aug[row][col] != 0:
                    pivot = row
                    break
            if pivot is None:
                continue

            if pivot != pivot_row:
                aug[pivot_row], aug[pivot] = aug[pivot], aug[pivot_row]

            inv_pivot = self._inv(aug[pivot_row][col])
            aug[pivot_row] = [self._mul(value, inv_pivot) for value in aug[pivot_row]]

            for row in range(n):
                if row == pivot_row:
                    continue
                factor = aug[row][col]
                if factor == 0:
                    continue
                aug[row] = [
                    int(aug[row][idx] ^ self._mul(factor, aug[pivot_row][idx]))
                    for idx in range(n + 1)
                ]
            pivot_row += 1
            if pivot_row >= n:
                break

        if pivot_row != n:
            raise ValueError("GF matrix is singular.")
        return [int(aug[row][n]) & self.mask for row in range(n)]

    def encode(self, payload_symbols: list[int]) -> list[int]:
        if len(payload_symbols) != self.payload_symbols:
            raise ValueError(
                f"payload_symbols length ({len(payload_symbols)}) must equal {self.payload_symbols}."
            )
        normalized = [int(symbol) & self.mask for symbol in payload_symbols]
        return [
            self._poly_eval(normalized, x=point)
            for point in self.evaluation_points
        ]

    def decode_erasures(self, observed_symbols: list[int | None]) -> OuterCodeDecodeResult:
        if len(observed_symbols) != self.codeword_symbols:
            raise ValueError(
                f"observed_symbols length ({len(observed_symbols)}) must equal {self.codeword_symbols}."
            )

        known_points: list[int] = []
        known_values: list[int] = []
        for idx, value in enumerate(observed_symbols):
            if value is None:
                continue
            known_points.append(int(self.evaluation_points[idx]))
            known_values.append(int(value) & self.mask)

        if len(known_points) < self.payload_symbols:
            return OuterCodeDecodeResult(
                payload_symbols=None,
                reconstructed_codeword_symbols=None,
                ok=False,
                status="insufficient_symbols",
                observed_symbol_count=len(known_points),
            )

        system_matrix = [
            [self._pow(point, power) for power in range(self.payload_symbols)]
            for point in known_points[: self.payload_symbols]
        ]
        rhs = known_values[: self.payload_symbols]

        try:
            payload = self._solve_linear_system(system_matrix, rhs)
        except Exception:
            return OuterCodeDecodeResult(
                payload_symbols=None,
                reconstructed_codeword_symbols=None,
                ok=False,
                status="singular_system",
                observed_symbol_count=len(known_points),
            )

        reconstructed = self.encode(payload)
        for idx, value in enumerate(observed_symbols):
            if value is None:
                continue
            if int(value) & self.mask != reconstructed[idx]:
                return OuterCodeDecodeResult(
                    payload_symbols=None,
                    reconstructed_codeword_symbols=reconstructed,
                    ok=False,
                    status="consistency_check_failed",
                    observed_symbol_count=len(known_points),
                )

        return OuterCodeDecodeResult(
            payload_symbols=payload,
            reconstructed_codeword_symbols=reconstructed,
            ok=True,
            status="ok",
            observed_symbol_count=len(known_points),
        )


class GF16OuterCodec(GF2mOuterCodec):
    """Small GF(16) evaluation code tailored for V3/V4 compatibility."""

    def __init__(self, payload_symbols: int, codeword_symbols: int) -> None:
        super().__init__(
            payload_symbols=payload_symbols,
            codeword_symbols=codeword_symbols,
            symbol_bits=4,
            primitive_poly=GF16_PRIMITIVE_POLY,
        )
