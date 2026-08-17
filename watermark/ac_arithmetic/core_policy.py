from __future__ import annotations


class ACFatalError(RuntimeError):
    """Fatal error for correctness-first embedding path."""

    def __init__(self, code: str, message: str):
        self.code = str(code)
        super().__init__(f"[AC_EMBED_FATAL:{self.code}] {message}")

