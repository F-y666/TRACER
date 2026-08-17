try:
    from .ac_arithmetic_final import ACArithmetic
    from .ac_arithmetic_final import ACArithmeticConfig
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    ACArithmetic = None
    ACArithmeticConfig = None
