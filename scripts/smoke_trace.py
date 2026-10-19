from langsmith import traceable

from support_agent.config import get_settings
from support_agent.logging import configure_logging, get_logger
from support_agent.observability import setup_tracing


@traceable(name="smoke_test", run_type="chain", tags=["phase-2"])
def hello(name: str) -> str:
    return f"hello {name}"


def main() -> None:
    settings = get_settings()
    configure_logging(settings)
    setup_tracing(settings)  # must run before any traced call
    log = get_logger(__name__)
    log.info("smoke_trace_start", project=settings.langsmith_project)
    result = hello("support-agent")
    log.info("smoke_trace_done", result=result)


if __name__ == "__main__":
    main()
