import logging

import structlog

from support_agent.config import Settings


def configure_logging(settings: Settings) -> None:
    """Configure standard logging and structured logging."""
    log_level = settings.log_level.upper()

    if settings.environment.lower() == "prod":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer()

    
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(message)s",
        force=True,
    )

    #For structuring the logs
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level)
        ),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str):
    """Return a structured logger."""
    return structlog.get_logger(name)
