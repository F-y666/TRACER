from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from .core_cdf import FixedPointCDF


class BucketCountACCore:
    def __init__(
        self,
        M: int,
        alpha: float,
        precision_B: int,
        entropy_tol_bits: float,
        entropy_max_iter: int,
        H_target_bits: float,
        use_legacy_fixed_entropy_target: bool,
        frame_bits: Sequence[int],
        pad_bit: int = 0,
        prob_mode: str = "adaptive",
        fixed_lambda: float = 0.5,
    ):
        self.M = int(M)
        self.alpha = float(alpha)
        self.precision_B = int(precision_B)
        self.entropy_tol_bits = float(entropy_tol_bits)
        self.entropy_max_iter = int(entropy_max_iter)
        self.H_target_bits = float(H_target_bits)
        self.use_legacy_fixed_entropy_target = bool(use_legacy_fixed_entropy_target)
        self.frame_bits = [int(x) for x in frame_bits]
        self.pad_bit = int(pad_bit)
        self.prob_mode = str(prob_mode).strip().lower().replace("-", "_")
        self.fixed_lambda = float(fixed_lambda)
        if self.prob_mode not in {"adaptive", "count_only", "uniform", "fixed"}:
            raise ValueError("prob_mode must be one of {'adaptive', 'count_only', 'uniform', 'fixed'}.")
        if not (0.0 <= self.fixed_lambda <= 1.0):
            raise ValueError("fixed_lambda must be in [0, 1].")

    @staticmethod
    def entropy_bits(p: List[float], eps: float = 1e-12) -> float:
        h = 0.0
        for x in p:
            if x > eps:
                h -= x * math.log2(x)
        return h

    @staticmethod
    def mix_with_uniform(p: List[float], lam: float) -> List[float]:
        M = len(p)
        u = 1.0 / M
        return [(1.0 - lam) * x + lam * u for x in p]

    def find_lambda_for_target_entropy(self, p_tilde: List[float], H_target_bits: float) -> Tuple[float, List[float], float]:
        M = len(p_tilde)
        H0 = self.entropy_bits(p_tilde)
        H1 = math.log2(M)

        if H_target_bits <= H0:
            return 0.0, p_tilde, H0
        if H_target_bits >= H1:
            return 1.0, [1.0 / M] * M, H1

        lo, hi = 0.0, 1.0
        best_lam, best_p, best_H = 0.0, p_tilde, H0
        best_err = float("inf")
        for _ in range(self.entropy_max_iter):
            mid = (lo + hi) / 2.0
            p_mid = self.mix_with_uniform(p_tilde, mid)
            H_mid = self.entropy_bits(p_mid)
            err = abs(H_mid - H_target_bits)
            if err < best_err:
                best_err, best_lam, best_p, best_H = err, mid, p_mid, H_mid
            if err <= self.entropy_tol_bits:
                break
            if H_mid < H_target_bits:
                lo = mid
            else:
                hi = mid
        return best_lam, best_p, best_H

    def baseline_bucket_probs(self, counts_prev: List[int]) -> List[float]:
        denom = sum(counts_prev) + self.M * self.alpha
        return [(c + self.alpha) / denom for c in counts_prev]

    def dynamic_target_entropy_bits(
        self,
        counts_prev: List[int],
        progress_bits: int,
        total_bits: int,
    ) -> Tuple[float, float, float]:
        baseline = self.baseline_bucket_probs(counts_prev)
        H_base = self.entropy_bits(baseline)
        H_max = math.log2(self.M)
        L_total = max(1, int(total_bits))
        progress = min(max(0, int(progress_bits)), L_total)
        L_remain = L_total - progress
        remain_ratio = float(L_remain) / float(L_total)
        H_target = H_base + (H_max - H_base) * remain_ratio
        return float(H_target), float(H_base), float(H_max)

    def entropy_controlled_bucket_probs_with_info(
        self,
        counts_prev: List[int],
        t: int,
        progress_bits: int = 0,
        total_bits: int | None = None,
    ) -> Tuple[List[float], dict]:
        del t  # reserved for future schedule extensions
        p_tilde = self.baseline_bucket_probs(counts_prev)
        H_base = self.entropy_bits(p_tilde)
        H_max = math.log2(self.M)
        if total_bits is None:
            total_bits = len(self.frame_bits)

        if self.prob_mode == "count_only":
            lam = 0.0
            p = p_tilde
            H_target = H_base
            H_after_mix = H_base
        elif self.prob_mode == "uniform":
            lam = 1.0
            p = [1.0 / self.M] * self.M
            H_target = H_max
            H_after_mix = H_max
        elif self.prob_mode == "fixed":
            lam = float(self.fixed_lambda)
            p = self.mix_with_uniform(p_tilde, lam)
            H_target = self.entropy_bits(p)
            H_after_mix = H_target
        elif self.use_legacy_fixed_entropy_target:
            H_target = float(self.H_target_bits)
            lam, p, H_after_mix = self.find_lambda_for_target_entropy(p_tilde, H_target)
        else:
            H_target, H_base, H_max = self.dynamic_target_entropy_bits(
                counts_prev=counts_prev,
                progress_bits=progress_bits,
                total_bits=total_bits,
            )
            lam, p, H_after_mix = self.find_lambda_for_target_entropy(p_tilde, H_target)
        info = {
            "H_target_bits": float(H_target),
            "H_base_bits": float(H_base),
            "H_max_bits": float(H_max),
            "lambda": float(lam),
            "H_after_mix_bits": float(H_after_mix),
            "prob_mode": str(self.prob_mode),
            "fixed_lambda": float(self.fixed_lambda),
            "legacy_fixed_entropy": bool(self.use_legacy_fixed_entropy_target),
            "progress_bits": int(progress_bits),
            "total_bits": int(total_bits if total_bits is not None else len(self.frame_bits)),
        }
        return p, info

    def entropy_controlled_bucket_probs(
        self,
        counts_prev: List[int],
        t: int,
        progress_bits: int = 0,
        total_bits: int | None = None,
    ) -> List[float]:
        p, _ = self.entropy_controlled_bucket_probs_with_info(
            counts_prev=counts_prev,
            t=t,
            progress_bits=progress_bits,
            total_bits=total_bits,
        )
        return p

    def get_message_prefix(self, total_bits: int) -> List[int]:
        if total_bits <= 0:
            return []
        out: List[int] = []
        for i in range(total_bits):
            if i < len(self.frame_bits):
                out.append(int(self.frame_bits[i]))
            else:
                out.append(self.pad_bit)
        return out

    @staticmethod
    def bits_to_int_msb(bits: Sequence[int]) -> int:
        v = 0
        for b in bits:
            v = (v << 1) | (int(b) & 1)
        return v

    def message_idx(self, consumed_bits: int, B: int) -> int:
        prefix_bits = self.get_message_prefix(consumed_bits + B)
        prefix_int = self.bits_to_int_msb(prefix_bits)
        return int(prefix_int & ((1 << B) - 1))

    @staticmethod
    def common_prefix_len(a: int, b: int, B: int) -> int:
        x = (a ^ b) & ((1 << B) - 1)
        if x == 0:
            return B
        return B - x.bit_length()

    def embed_step_with_info(
        self,
        interval: Tuple[int, int],
        probs: List[float],
        consumed_bits: int,
    ) -> Tuple[int, Tuple[int, int], int, dict]:
        L, U = interval
        B = self.precision_B
        FULL = 1 << B
        if not (0 <= L < U <= FULL):
            raise ValueError(f"invalid AC interval: {interval}")
        width = U - L
        cdf = FixedPointCDF.build(probs, width)
        theta = self.message_idx(consumed_bits, B)
        if not (L <= theta < U):
            raise ValueError(f"theta={theta} not in interval={interval}")

        b_t, chosen_L, chosen_U = FixedPointCDF.locate_by_value(L, cdf, theta)
        if chosen_U <= chosen_L:
            raise RuntimeError(f"zero-mass target bucket: b={b_t}")

        k = self.common_prefix_len(chosen_L, chosen_U - 1, B)
        new_consumed = consumed_bits + k

        mask = (1 << B) - 1
        newL = (chosen_L << k) & mask
        newU_inc = ((chosen_U - 1) << k) & mask
        newU_inc |= (1 << k) - 1
        newU = newU_inc + 1
        if newU > FULL:
            newU = FULL
        if not (0 <= newL < newU <= FULL):
            raise ValueError("updated interval invalid")

        theta2 = self.message_idx(new_consumed, B)
        if not (newL <= theta2 < newU):
            raise ValueError("post-update theta not in interval")

        info = {
            "k": int(k),
            "bitpos_before": int(consumed_bits),
            "bitpos_after": int(new_consumed),
            "interval_before": [int(L), int(U)],
            "interval_after": [int(newL), int(newU)],
            "interval_width_before": int(width),
            "interval_width_after": int(newU - newL),
            "chosen_interval": [int(chosen_L), int(chosen_U)],
            "chosen_width": int(chosen_U - chosen_L),
            "theta": int(theta),
        }
        return int(b_t), (int(newL), int(newU)), int(new_consumed), info

    def embed_step(
        self,
        interval: Tuple[int, int],
        probs: List[float],
        consumed_bits: int,
    ) -> Tuple[int, Tuple[int, int], int]:
        b_t, new_interval, new_consumed, _ = self.embed_step_with_info(
            interval=interval,
            probs=probs,
            consumed_bits=consumed_bits,
        )
        return int(b_t), new_interval, int(new_consumed)

    def decode_step(
        self,
        interval: Tuple[int, int],
        probs: List[float],
        b_obs: int,
    ) -> Tuple[Tuple[int, int], str]:
        L, U = interval
        B = self.precision_B
        FULL = 1 << B
        if not (0 <= L < U <= FULL):
            raise ValueError(f"invalid AC interval: {interval}")
        if not (0 <= int(b_obs) < self.M):
            raise ValueError(f"invalid bucket index: {b_obs}")
        width = U - L
        cdf = FixedPointCDF.build(probs, width)
        chosen_L, chosen_U = FixedPointCDF.bucket_range(L, cdf, int(b_obs))
        if chosen_U <= chosen_L:
            return interval, ""

        k = self.common_prefix_len(chosen_L, chosen_U - 1, B)
        emitted = "" if k == 0 else format((chosen_L >> (B - k)) & ((1 << k) - 1), f"0{k}b")

        mask = FULL - 1
        newL = (chosen_L << k) & mask
        newU_inc = ((chosen_U - 1) << k) & mask
        newU_inc |= (1 << k) - 1
        newU = newU_inc + 1
        if newU > FULL:
            newU = FULL
        if not (0 <= newL < newU <= FULL):
            raise ValueError("updated interval invalid")
        return (int(newL), int(newU)), emitted
