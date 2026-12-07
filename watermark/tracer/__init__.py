try:
    from .tracer import Tracer
    from .tracer import TracerConfig
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    Tracer = None
    TracerConfig = None
