from __future__ import annotations

import hmac
import hashlib
from typing import List, Tuple


class BucketPRF:
    """Assign tokens to keyed buckets using the frame and local token offset."""

    def __init__(self, key: bytes, M: int):
        if M <= 0:
            raise ValueError("M must be positive.")
        self.key = bytes(key)
        self.M = int(M)

    @staticmethod
    def _prf_hmac_sha256_int(key: bytes, msg: bytes) -> int:
        digest = hmac.new(key, msg, hashlib.sha256).digest()
        return int.from_bytes(digest, byteorder="big", signed=False)

    def bucket(
        self,
        *,
        token_id: int,
        frame_idx: int,
        local_step: int,
    ) -> int:
        msg = (
            b"frame|"
            + int(frame_idx).to_bytes(8, "big", signed=False)
            + int(local_step).to_bytes(8, "big", signed=False)
            + int(token_id).to_bytes(8, "big", signed=False)
        )
        h = self._prf_hmac_sha256_int(self.key, msg)
        return int(h % self.M)

    def count_update(
        self,
        counts_prev: List[int],
        *,
        token_id: int,
        frame_idx: int,
        local_step: int,
    ) -> Tuple[int, List[int]]:
        if len(counts_prev) != self.M:
            raise ValueError(f"counts_prev length must be M={self.M}")
        s_t = self.bucket(token_id=token_id, frame_idx=frame_idx, local_step=local_step)
        counts_next = list(counts_prev)
        counts_next[s_t] += 1
        return s_t, counts_next
