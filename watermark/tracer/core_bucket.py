from __future__ import annotations

import hmac
import hashlib
from typing import List, Tuple


class BucketPRF:
    """
    Unique bucket definition:
      Bucket(k, t, v) = Int(PRF(k, t || id(v))) mod M
    """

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
        t: int | None = None,
        token_id: int | None = None,
        *,
        frame_idx: int | None = None,
        local_step: int | None = None,
    ) -> int:
        if token_id is None:
            raise ValueError("token_id must be provided.")

        if frame_idx is not None or local_step is not None:
            if frame_idx is None or local_step is None:
                raise ValueError("frame_idx and local_step must both be provided for frame-aware bucketing.")
            msg = (
                b"frame|"
                + int(frame_idx).to_bytes(8, "big", signed=False)
                + int(local_step).to_bytes(8, "big", signed=False)
                + int(token_id).to_bytes(8, "big", signed=False)
            )
        else:
            if t is None:
                raise ValueError("t must be provided for legacy bucketing.")
            msg = int(t).to_bytes(8, "big", signed=False) + int(token_id).to_bytes(8, "big", signed=False)
        h = self._prf_hmac_sha256_int(self.key, msg)
        return int(h % self.M)

    def count_update(
        self,
        counts_prev: List[int],
        t: int | None = None,
        token_id: int | None = None,
        *,
        frame_idx: int | None = None,
        local_step: int | None = None,
    ) -> Tuple[int, List[int]]:
        if len(counts_prev) != self.M:
            raise ValueError(f"counts_prev length must be M={self.M}")
        s_t = self.bucket(t=t, token_id=token_id, frame_idx=frame_idx, local_step=local_step)
        counts_next = list(counts_prev)
        counts_next[s_t] += 1
        return s_t, counts_next
