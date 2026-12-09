# Copyright 2024 THU-BPM MarkLLM.
# SPDX-License-Identifier: Apache-2.0
# Modified for TRACER.

class TypeMismatchException(Exception):
    """Exception raised when a type mismatch is found in the data."""
    def __init__(self, expected_type: type, found_type: type, message: str = ""):
        self.expected_type = expected_type
        self.found_type = found_type
        self.message = message
        super().__init__(self.message or f"Expected all items to be of type {self.expected_type.__name__}, but found type {self.found_type.__name__}.")


class ConfigurationError(Exception):
    """Exception raised for errors in the configuration of success rate calculators."""
    def __init__(self, message: str):
        self.message = message
        super().__init__(self.message)
