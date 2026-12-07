"""Expose the evaluation modules from their experiments directory."""

from pathlib import Path

__path__.append(str(Path(__file__).resolve().parent / "experiments"))
